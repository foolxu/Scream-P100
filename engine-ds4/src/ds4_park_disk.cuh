// ds4_park_disk.cuh (29 Dec 2026): parked conversations on disk, so that they outlive the engine. The idea is engine-mg's MG_PARK_DIR (Keoian, #123); the files
// hold this engine's pieces. A conversation goes to a file when RAM's pool lets go of it (the one unused for the longest time) and when the engine ends
// (QUIT, stdin closed, SIGTERM); it comes back into the pool, and from there to the cards, when a prompt shares more with it than with anything in RAM.
//   DS4_PARK_DIR        the folder (made with mode 0700). Not set: no files, nothing changes
//   DS4_PARK_DISK_GIB   the most the files of this model take (32); the ones unused for the longest time go first
//   DS4_PARK_DISK_MIN   shorter conversations are not written (2048 tokens)
// The files hold the conversations' tokens and rows as they are, not encrypted: whoever reads the folder reads the conversations.
// A file: Head, its copies (Rec), a check for each piece of rows, the tokens, the pieces, the copies of the rings. It is written under a .tmp name that becomes the
// file when it is complete, without fsync: every part has a check, and a file that does not pass is deleted and the conversation read again.
#pragma once
#include <cerrno>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#include "ds4_park.cuh"

namespace ds4 {

inline uint64_t mix64(uint64_t h, uint64_t w) {
    h = (h ^ w) * 0x9FB21C651E98DF25ull;
    return h ^ (h >> 29);
}
inline uint64_t check1(const uint8_t* p, size_t n) {   // four lanes of 8-byte words
    uint64_t h[4] = {1, 2, 3, 4}, w[4];
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        std::memcpy(w, p + i, 32);
        for (int k = 0; k < 4; ++k) h[k] = mix64(h[k], w[k]);
    }
    std::memset(w, 0, 32), std::memcpy(w, p + i, n - i);
    uint64_t r = n;
    for (int k = 0; k < 4; ++k) r = mix64(mix64(r, h[k]), w[k]);
    return r;
}
inline uint64_t check(const void* p, size_t n) {   // the parts of 1 MB on up to 8 threads
    std::vector<uint64_t> s((n + (1 << 20) - 1) >> 20);
    on_threads(s.size(), 8, [&](size_t i) { s[i] = check1((const uint8_t*) p + (i << 20), std::min(n - (i << 20), (size_t) 1 << 20)); });
    uint64_t r = n;
    for (const uint64_t x : s) r = mix64(r, x);
    return r;
}

struct ParkDisk {
    static constexpr const char *MAGIC = "DS4PARK1", *EXT = ".ds4park";
    struct Head {
        char magic[8];
        uint64_t fp, meta;   // the model and the layout; the check of all that stands before the pieces (this field 0)
        int32_t ntok, pend, nsnap, nrow;
    };
    struct Rec { int32_t pos, lack, back, zero; uint64_t sum; };   // (Park::Snap)
    struct File {
        std::string path;
        std::vector<int> toks;
        std::vector<Rec> snaps;
        std::vector<uint64_t> rows;
        int pend = 0;
        size_t bytes = 0;
        double used = 0;   // seconds since 1970: the file's time, renewed when it is used
    };
    struct Fd {
        int f;
        ~Fd() { if (f >= 0) ::close(f); }
        bool all(void* p, size_t n, bool write) {
            for (char* c = (char*) p; n;) {
                const ssize_t r = write ? ::write(f, c, std::min(n, (size_t) 1 << 24)) : ::read(f, c, std::min(n, (size_t) 1 << 24));
                if (r < 0 && errno == EINTR) continue;
                if (r <= 0) return false;
                c += r, n -= (size_t) r;
            }
            return true;
        }
    };
    std::string dir, prefix;
    std::vector<File> files;
    size_t cap = 0, piece[2] = {};
    int min_len = 0, gain = 0;
    uint64_t fp = 0;

    bool on() const { return !dir.empty(); }
    static double wall() { return (double) std::time(nullptr); }
    size_t held() const {
        size_t n = 0;
        for (const File& f : files) n += f.bytes;
        return n;
    }
    static size_t meta_bytes(const Head& h) { return sizeof h + (size_t) h.nsnap * sizeof(Rec) + (size_t) h.nrow * 8 + (size_t) h.ntok * 4; }
    size_t size_of(const Head& h) const { return meta_bytes(h) + (size_t) h.nrow * piece[0] + (size_t) h.nsnap * piece[1]; }
    static std::vector<uint8_t> pack(Head h, const File& f) {
        std::vector<uint8_t> v;
        const auto put = [&](const void* p, size_t n) { v.insert(v.end(), (const uint8_t*) p, (const uint8_t*) p + n); };
        h.meta = 0;
        put(&h, sizeof h), put(f.snaps.data(), f.snaps.size() * sizeof(Rec)), put(f.rows.data(), f.rows.size() * 8), put(f.toks.data(), f.toks.size() * 4);
        h.meta = check(v.data(), v.size());
        std::memcpy(v.data(), &h, sizeof h);
        return v;
    }
    // what stands before the pieces. false: not a whole file of this engine (mine: its name says that it should be)
    bool open_file(const std::string& path, Fd& d, File& f) const {
        Head h{};
        struct stat st{};
        d.f = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (d.f < 0 || ::fstat(d.f, &st) || !d.all(&h, sizeof h, false) || std::memcmp(h.magic, MAGIC, 8) || h.fp != fp || h.ntok < 1 || h.nsnap < 1 || h.nsnap > 64 ||
            h.nrow != (h.ntok + PARK_POS - 1) / PARK_POS || size_of(h) != (size_t) st.st_size) return false;
        f.path = path, f.pend = h.pend, f.bytes = (size_t) st.st_size, f.used = (double) st.st_mtime;
        f.snaps.resize((size_t) h.nsnap), f.rows.resize((size_t) h.nrow), f.toks.resize((size_t) h.ntok);
        if (!d.all(f.snaps.data(), f.snaps.size() * sizeof(Rec), false) || !d.all(f.rows.data(), f.rows.size() * 8, false) || !d.all(f.toks.data(), f.toks.size() * 4, false)) return false;
        Head again;
        std::memcpy(&again, pack(h, f).data(), sizeof again);
        return again.meta == h.meta;
    }
    // model: the files that it is read from (their names, sizes and times), layout: what else must be the same
    void setup(const std::vector<std::string>& model, const std::string& layout, const size_t (&bytes)[2], int min_gain) {
        const char* d = std::getenv("DS4_PARK_DIR");
        if (!d || !*d) return;
        dir = d, piece[0] = bytes[0], piece[1] = bytes[1], gain = min_gain;
        cap = (size_t) std::max(0, env_i("DS4_PARK_DISK_GIB", 32)) << 30, min_len = std::max(1, env_i("DS4_PARK_DISK_MIN", 2048));
        std::string id = layout + " " + std::to_string(bytes[0]) + " " + std::to_string(bytes[1]);
        for (const std::string& p : model) {
            struct stat st{};
            ::stat(p.c_str(), &st);
            id += "|" + p.substr(p.find_last_of('/') + 1) + ":" + std::to_string((long long) st.st_size) + ":" + std::to_string((long long) st.st_mtime);
        }
        fp = check(id.data(), id.size());
        char hex[20];
        std::snprintf(hex, sizeof hex, "%016llx-", (unsigned long long) fp);
        prefix = hex;
        ::mkdir(dir.c_str(), 0700);
        DIR* const dp = ::opendir(dir.c_str());
        if (!dp || ::access(dir.c_str(), W_OK)) {
            std::fprintf(stderr, "ds4 serve: DS4_PARK_DIR %s cannot be used (%s): no conversations on disk\n", dir.c_str(), std::strerror(errno));
            if (dp) ::closedir(dp);
            dir.clear();
            return;
        }
        int other = 0;
        const auto ends = [](const std::string& s, const std::string& t) { return s.size() >= t.size() && s.compare(s.size() - t.size(), t.size(), t) == 0; };
        while (const dirent* e = ::readdir(dp)) {
            const std::string nm = e->d_name, path = dir + "/" + nm;
            const bool mine = nm.rfind(prefix, 0) == 0, tmp = ends(nm, std::string(EXT) + ".tmp");
            if (!mine || (!tmp && !ends(nm, EXT))) { other += ends(nm, EXT); continue; }
            Fd fd{-1};
            File f;
            if (!tmp && open_file(path, fd, f)) files.push_back(std::move(f));
            else if (!tmp && fd.f < 0) std::fprintf(stderr, "ds4 serve: %s cannot be opened (%s): left alone\n", path.c_str(), std::strerror(errno));
            else ::unlink(path.c_str()), std::fprintf(stderr, "ds4 serve: %s is not whole: deleted\n", path.c_str());
        }
        ::closedir(dp);
        std::fprintf(stderr, "ds4 serve: %zu conversations of this model on disk in %s, %.2f GB (at most %zu GiB, from %d tokens on)%s\n", files.size(), dir.c_str(), held() / 1e9, cap >> 30,
                     min_len, other ? ("; " + std::to_string(other) + " files of other models").c_str() : "");
    }
    void drop(size_t i) {
        ::unlink(files[i].path.c_str());
        files.erase(files.begin() + (long) i);
    }
    // a text goes on from another one's last prompt (pend: where that ended): the other one is an older form of it
    bool older(const std::vector<int>& a, int pend, const std::vector<int>& now) const { return Park::common(a, now.data(), (int) now.size()) + gain > pend; }
    bool save(const Park::Conv& e) {
        const int n = (int) e.toks.size();
        if (!on() || n < min_len || e.snaps.empty()) return false;
        for (File& f : files)
            if (f.toks == e.toks) {   // it came from there and nothing was added
                f.used = wall(), ::utimensat(AT_FDCWD, f.path.c_str(), nullptr, 0);
                return true;
            }
        const double t0 = now_s();
        Head h{};
        std::memcpy(h.magic, MAGIC, 8);
        h.fp = fp, h.ntok = n, h.pend = e.pend, h.nsnap = (int) e.snaps.size(), h.nrow = (int) e.rows.size();
        const size_t need = size_of(h);
        struct statvfs vf{};
        const bool room = ::statvfs(dir.c_str(), &vf) == 0 && (size_t) vf.f_bavail * vf.f_frsize > need + ((size_t) 2 << 30);   // (2 GiB of the disk stay free)
        if (need > cap || !room) {
            std::fprintf(stderr, "ds4 serve: a conversation of %d tokens (%.2f GB) is not written: %s\n", n, need / 1e9, room ? "more than DS4_PARK_DISK_GIB" : "the disk is nearly full");
            return false;
        }
        File f;
        f.toks = e.toks, f.pend = e.pend, f.bytes = need, f.used = wall();
        for (const Park::Ram& r : e.rows) f.rows.push_back(check(r->p, piece[0]));
        for (const Park::Snap& s : e.snaps) f.snaps.push_back({s.pos, s.lack, s.back, 0, check(s.r->p, piece[1])});
        f.path = dir + "/" + prefix + std::to_string((long long) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count()) + EXT;
        const std::string tmp = f.path + ".tmp";
        bool ok;
        int err = 0;
        {
            Fd d{::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600)};
            std::vector<uint8_t> m = pack(h, f);
            ok = d.f >= 0 && d.all(m.data(), m.size(), true);
            for (size_t i = 0; ok && i < e.rows.size(); ++i) ok = d.all(e.rows[i]->p, piece[0], true);
            for (size_t i = 0; ok && i < e.snaps.size(); ++i) ok = d.all(e.snaps[i].r->p, piece[1], true);
            err = errno;
        }
        if (!ok || ::rename(tmp.c_str(), f.path.c_str())) {
            ::unlink(tmp.c_str());
            std::fprintf(stderr, "ds4 serve: a conversation of %d tokens could not be written (%s)\n", n, std::strerror(ok ? errno : err));
            return false;
        }
        for (size_t i = 0; i < files.size();)
            if (older(files[i].toks, files[i].pend, e.toks)) drop(i);
            else ++i;
        files.push_back(std::move(f));
        while (held() > cap) {   // (the new one fits by itself)
            size_t o = 0;
            for (size_t i = 1; i + 1 < files.size(); ++i) if (files[i].used < files[o].used) o = i;
            drop(o);
        }
        std::fprintf(stderr, "ds4 serve: a conversation of %d tokens written to disk in %.0f ms (%.2f GB; %zu there, %.2f GB)\n", n, (now_s() - t0) * 1e3, need / 1e9, files.size(), held() / 1e9);
        return true;
    }
    // a file's conversation into the pool's memory (get(kind, its tokens): a piece, nullptr: no room). nullptr: no room, or the file is not right and is gone
    std::shared_ptr<Park::Conv> load(const std::string& path, const std::function<Park::Ram(int, const std::vector<int>&)>& get) {
        const double t0 = now_s();
        size_t at = 0;
        const auto find = [&] {
            for (at = 0; at < files.size(); ++at) if (files[at].path == path) return true;
            return false;
        };
        if (!find()) return nullptr;
        Fd d{-1};
        File f;
        bool ok = open_file(path, d, f) && f.toks == files[at].toks;
        const auto e = std::make_shared<Park::Conv>();
        const auto part = [&](int kind, uint64_t sum) -> Park::Ram {
            Park::Ram r = get(kind, f.toks);
            if (r) ok = d.all(r->p, piece[kind], false) && check(r->p, piece[kind]) == sum;
            return r;
        };
        for (size_t i = 0; ok && i < f.rows.size(); ++i) {
            e->rows.push_back(part(0, f.rows[i]));
            if (!e->rows.back()) return nullptr;
        }
        for (size_t i = 0; ok && i < f.snaps.size(); ++i) {
            const Rec& s = f.snaps[i];
            e->snaps.push_back({s.pos, s.lack, s.back, part(1, s.sum)});
            if (!e->snaps.back().r) return nullptr;
        }
        if (!find()) return nullptr;   // (making room may have written other conversations, and those may have pushed it out)
        if (!ok) {
            std::fprintf(stderr, "ds4 serve: %s is not right: deleted, the conversation is read again\n", path.c_str());
            drop(at);
            return nullptr;
        }
        ::posix_fadvise(d.f, 0, 0, POSIX_FADV_DONTNEED);   // (the page cache is the Engram table's)
        files[at].used = wall(), ::utimensat(AT_FDCWD, path.c_str(), nullptr, 0);
        e->toks = std::move(f.toks), e->pend = f.pend;
        std::fprintf(stderr, "ds4 serve: a conversation of %zu tokens read from disk in %.0f ms (%.2f GB)\n", e->toks.size(), (now_s() - t0) * 1e3, f.bytes / 1e9);
        return e;
    }
};

}   // namespace ds4
