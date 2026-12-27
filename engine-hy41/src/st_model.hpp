// st_model.hpp (24 Dec 2026): a Hugging Face model folder (model.safetensors.index.json + shards) read in place: every shard mapped, its
// tensors by name. Shards that are missing are only an error when one of their tensors is asked for.
#pragma once
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct StTensor {
    std::string name, dtype;
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
    int fd = -1;          // the shard, for readers that want the bytes without the mapping
    size_t off = 0;
    int64_t rows() const { return shape.empty() ? 1 : shape[0]; }
    int64_t cols() const { int64_t n = 1; for (size_t i = 1; i < shape.size(); ++i) n *= shape[i]; return n; }
};
class StModel {
    std::map<std::string, StTensor> t_;
    std::map<std::string, std::string> where_;
    struct Map { const uint8_t* p; size_t n; int fd; };
    std::vector<Map> maps_;
    // a JSON string at p (after its opening quote); p goes past the closing one
    static std::string str(const char*& p) {
        std::string s;
        while (*p != '"') { if (*p == '\\') ++p; s += *p++; }
        ++p;
        return s;
    }
    void shard(const std::string& path) {
        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return;
        struct stat st;
        if (fstat(fd, &st) || st.st_size < 8) throw std::runtime_error("cannot read " + path);
        const uint8_t* m = (const uint8_t*) mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
        if (m == MAP_FAILED) throw std::runtime_error("cannot map " + path);
        maps_.push_back({m, (size_t) st.st_size, fd});
        uint64_t n;
        std::memcpy(&n, m, 8);
        const std::string h((const char*) m + 8, n);
        const char* p = h.c_str();
        while (*p && *p != '{') ++p;
        ++p;
        while (true) {
            while (*p && *p != '"' && *p != '}') ++p;
            if (*p != '"') break;
            ++p;
            StTensor t;
            t.name = str(p);
            while (*p != '{') ++p;
            const char* e = p;
            for (bool in = false; in || *e != '}'; ++e) {   // (no inner objects, but __metadata__'s strings hold braces)
                if (*e == '\\') ++e;
                else if (*e == '"') in = !in;
            }
            const std::string b(p, e);
            p = e + 1;
            if (t.name == "__metadata__") continue;
            auto nums = [&](const char* key) {
                std::vector<int64_t> v;
                const char* q = std::strstr(b.c_str(), key);
                if (!q) return v;
                for (q = std::strchr(q, '[') + 1; *q != ']';) { char* z; v.push_back(std::strtoll(q, &z, 10)); q = z; while (*q == ',' || *q == ' ') ++q; }
                return v;
            };
            const char* d = std::strstr(b.c_str(), "\"dtype\"");
            d = std::strchr(d + 7, '"') + 1;
            t.dtype = str(d);
            t.shape = nums("\"shape\"");
            const auto o = nums("\"data_offsets\"");
            t.off = 8 + n + o[0], t.nbytes = o[1] - o[0], t.data = m + t.off, t.fd = fd;
            if (t.off + t.nbytes > (size_t) st.st_size) throw std::runtime_error(path + " is cut short");
            t_[t.name] = t;
        }
    }
public:
    // the files' pages leave the RAM; whoever reads a tensor later gets it from the disk again
    void forget() const { for (const Map& m : maps_) madvise((void*) m.p, m.n, MADV_DONTNEED), posix_fadvise(m.fd, 0, 0, POSIX_FADV_DONTNEED); }
    std::string dir;
    explicit StModel(const std::string& d) : dir(d) {
        std::ifstream f(d + "/model.safetensors.index.json");
        if (!f) throw std::runtime_error("no model.safetensors.index.json in " + d);
        std::stringstream ss;
        ss << f.rdbuf();
        const std::string s = ss.str();
        const char* p = std::strstr(s.c_str(), "\"weight_map\"");
        if (!p) throw std::runtime_error("no weight_map in " + d);
        p = std::strchr(p, '{') + 1;
        std::set<std::string> files;
        while (true) {
            while (*p != '"' && *p != '}') ++p;
            if (*p == '}') break;
            ++p;
            const std::string k = str(p);
            while (*p != '"') ++p;
            ++p;
            files.insert(where_[k] = str(p));
        }
        for (auto& x : files) shard(d + "/" + x);
    }
    bool has(const std::string& n) const { return t_.count(n) > 0; }
    const StTensor& t(const std::string& n) const {
        auto i = t_.find(n);
        if (i != t_.end()) return i->second;
        auto w = where_.find(n);
        throw std::runtime_error(w == where_.end() ? "the model has no tensor " + n : n + " is in " + w->second + ", which is not in " + dir);
    }
};
