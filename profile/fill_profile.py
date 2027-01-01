#!/usr/bin/env python3
"""Writes a run config for Strata's server (serve/server.py --config) from one of the templates in this folder.

    python3 profile/fill_profile.py --models /data/flash-next --mtp /data/flash-next/mtp/rt \
        --tokenizer /data/flash-next/tokenizer --vision-exe /opt/strata-v0.2.9/build-vision/bin/strata-vision \
        --logs /var/tmp --out my-profile.json

--models     the folder with the model's files (both IQ3_S shards, or the four UD-Q4_K_XL parts, or Edge0's four files in
             edge0-145b/ beside the IQ3_S's second shard) and mmproj-Qwen3.8-Flash-Next-BF16.gguf (qwen4_35b: Unsloth's
             mmproj-F16.gguf)
--model      iq3_s (default): ISTA-DASLab's IQ3_S, flash-next-iq3s-512k.template.json; q4_k_xl: Unsloth's UD-Q4_K_XL,
             flash-next-q4_k_xl-512k.template.json (README, "Unsloth's UD-Q4_K_XL"; its 256k one with
             --template profile/flash-next-q4_k_xl-256k.template.json); edge0: Edge0's Edge0-145B-NVFP4,
             flash-next-edge0-512k.template.json (README, "Edge0-145B"); qwen4_35b: Unsloth's UD-Q4_K_XL of Qwen4-35B-A3B,
             on q4e (engine-q4e/build/q4e) qwen4-35b-q4e-768k.template.json, or its -one template with --one-chat (docs/Q4E.md);
             with --engine split qwen4-35b-q4_k_xl-768k.template.json and build-q35/split/strata-split-2 (docs/QWEN4-35B.md; its
             draft layer is in the GGUF, so --mtp is unused)
--engine     for qwen4_35b: q4e (default), our own engine (four chats at once, or one with --one-chat; docs/Q4E.md); split:
             strata-split-2. The other models: split only (the default for them)
--quant      for qwen4_35b on q4e (docs/Q4E.md, "Other weights"): q4_k_xl (default), Unsloth's UD-Q4_K_XL; q5_k_xl,
             Unsloth's UD-Q5_K_XL (one conversation, 262,144 positions on two 16 GB cards, the read in chunks of 1024: its
             weights leave ~1.7 GB a card); abliterated, SC117's abliterated UD-Q4_K_XL (refusals removed; the same settings as
             q4_k_xl); q3_k_xl, Unsloth's UD-Q3_K_XL (IQ3_S / IQ4_XS gate/up experts; q4_k_xl's settings, and the four-chat config
             reads in chunks of 4096)
--one-chat   with --engine q4e: one conversation at a time (qwen4-35b-q4e-768k-one.template.json: no extra slots, the read in
             chunks of 4096; docs/Q4E.md, "One chat or four")
--tables-pin with --engine q4e: Q4E_TABLES_PIN=1, PLE's table (10.7 GB) page-locked, so the kernel cannot swap it out when RAM runs
             short; the same bits. setup.sh gives it on machines with 64 GB of RAM or less (docs/Q4E.md, "Parked conversations")
--mtp        the MTP draft layer's runtime folder (dense.bin, dense.txt, experts.bin; README, "The MTP draft layer")
--tokenizer  the tokenizer folder (vocab.json, merges.txt, chat_template.jinja ...; README, "The tokenizer folder")
--vision-exe Strata's strata-vision; leave it out to run without pictures (the "vision" block and --vision go)
--pictures-gpu the picture encoder on the first card of --gpu (vision.cuda_device), only while pictures come: the engine's --vram-elastic
             ("vram_elastic": true) and the vision block's "gpu", "elastic", "elastic_mib" 1623 (the encoder's 1,367 MiB
             peak with ISTA-DASLab's BF16 projector at 1,024 picture tokens, plus 256) and "elastic_idle_s" 120. The first
             picture lends that much of each card's expert slots to the driver and starts the encoder (a few seconds); 120 s
             after the last one the encoder stops and the slots come back (docs/GUIDE.md, "Pictures on a card"). Needs
             --vision-exe, the default 96 GB mode
--cpu-experts FNX_CPU_EXPERTS=1: a decode window's routed experts that are not in VRAM computed on the CPU from their RAM copies
             while the cards compute the ones that are, instead of copied to the cards first (docs/GUIDE.md, "Missing experts
             on the CPU"). --model q4_k_xl in the default 96 GB mode only: the CPU path decodes that file's expert types
             (Q4_K, Q5_K, Q5_1, Q8_0; IQ4_NL too), and needs every expert's copy in RAM. Each card's copies then sit on the
             memory of the CPU the card hangs from (FNX_NUMA_EXPERTS). NOT BIT-EXACT: the CPU sums in fp32 where the
             cards' kernels sum in fp16, so the answers are not the same bits as without it, and two runs with it are
             not the same bits as each other
--route-prior FNX_ROUTE_PRIOR: 0 (default) is exact; 0.15 is our production setting, faster and lossy (README)
--draft-vocab another draft vocabulary than engine/data/draft_vocab_sl.bin, e.g. engine/data/draft_vocab_en.bin
--exe        the engine, if build.sh was run with another build directory (default build/split/strata-split-2; with
             --ram 32, and --ram 64 with --model q4_k_xl, the low-RAM engine, build-32g/split/strata-split-2 from
             'bash build.sh --32g')
--gpu        the two P100 as nvidia-smi numbers them (default "0,1")
--ram        96 (default): the template as it is; 64: the 64 GB mode. With IQ3_S (README, "64 GB of RAM"): FNX_PLE_RAM=0,
             FNX_EXPERT_DYN_GIB=13, --max-context 262144 without YaRN, --conversation-cache-mib 2000. With --model q4_k_xl
             (docs/GUIDE.md, "UD-Q4_K_XL on 64 GB"; exact, not with --fast): FNX_SSD_EXPERTS=1, FNX_SSD_RAM_GIB (--ssd-ram-gib,
             default 25), FNX_SSD_AHEAD=1, no FNX_EXPERT_DYN_GIB, --conversation-cache-mib 1000, the 524,288 positions kept.
             32: the 32 GB mode (docs/GUIDE.md, "32 GB of RAM"; --model q4_k_xl with --coder or --fast): FNX_SSD_EXPERTS=1
             (no expert pinned in RAM, the Coder's experts the cards do not hold in a RAM tier filled from the model's files),
             FNX_SSD_RAM_GIB (--ssd-ram-gib), FNX_PF_TAIL_MIB=2700, no FNX_EXPERT_DYN_GIB, --conversation-cache-mib 1500.
             With --coder alone the profile's routing stays exact (λ 0): the Coder's answers of 96 GB, bit for bit
--ssd-ram-gib the low-RAM engine's RAM tier, at most GiB a card, sized by need below that (default 9.5 with --ram 32, of
             which the Coder's experts take 8.5; 25 with --ram 64 --model q4_k_xl)
--coder      FNX_EXPERT_MASK=engine/data/coder_mask.txt: the router picks only from the 256 experts a layer that
             ISTA-DASLab's Coder release keeps (README, "Coder"); faster, a different model than the full one (lossy against
             it), for code
--fast       the fast UD-Q4_K_XL (docs/GUIDE.md, "Fast UD-Q4_K_XL"; --model q4_k_xl only): the Coder mask as --coder plus
             FNX_ROUTE_PRIOR=1.0 and FNX_ONEHOP=2. LOSSY: answers are worded differently from the exact profile and
             instructions in other languages than English may be ignored; for code and English

Every path the config names is checked; a missing one is reported and nothing is written. Anything else (the context
length, other switches) is edited in the written JSON; docs/SWITCHES.md lists the switches.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RELEASE = HERE.parent
# per model: its template and its files (the first is --native; the engine finds the others beside it)
MODELS = {
    "iq3_s": ("flash-next-iq3s-512k.template.json",
              [f"Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-0000{i}-of-00002.gguf" for i in (1, 2)]),
    "q4_k_xl": ("flash-next-q4_k_xl-512k.template.json",
                [f"Qwen3.8-Flash-Next-UD-Q4_K_XL-0000{i}-of-00004.gguf" for i in (1, 2, 3, 4)]),
    # Edge0-145B: the skeleton GGUF is --native, the latent experts and D/U beside it (FNX_LATENT), the lookup table from the
    # IQ3_S's second shard (FNX_LATENT_PLE, checked below)
    "edge0": ("flash-next-edge0-512k.template.json",
              ["model-skeleton.gguf", "experts.bin", "latent_dense_q8.bin", "labels.bin"]),
    # Qwen4-35B-A3B (docs/QWEN4-35B.md): its own engine build (MODEL=q35 bash build.sh, build-q35/), its draft layer inside the GGUF
    # (--mtp nextn), pictures through Unsloth's mmproj-F16.gguf
    "qwen4_35b": ("qwen4-35b-q4_k_xl-768k.template.json",
                  [f"Qwen4-35B-A3B-UD-Q4_K_XL-0000{i}-of-00002.gguf" for i in (1, 2)]),
}
# Qwen4-35B-A3B's weights on q4e (docs/Q4E.md, "Other weights"): the files and the name the server reports. The templates name
# UD-Q4_K_XL's files; another quant swaps them (12 Dec 2026)
QWEN4_QUANTS = {
    "q4_k_xl": ("Qwen4-35B-A3B-UD-Q4_K_XL-0000{}-of-00002.gguf", "qwen4-35b-a3b-ud-q4_k_xl"),
    "q5_k_xl": ("Qwen4-35B-A3B-UD-Q5_K_XL-0000{}-of-00002.gguf", "qwen4-35b-a3b-ud-q5_k_xl"),
    "abliterated": ("Qwen4-35B-A3B-abliterated-UD-Q4_K_XL-0000{}-of-00002.gguf", "qwen4-35b-a3b-ud-q4_k_xl-abliterated"),
    "q3_k_xl": ("Qwen4-35B-A3B-UD-Q3_K_XL-0000{}-of-00002.gguf", "qwen4-35b-a3b-ud-q3_k_xl"),
}
# UD-Q5_K_XL on two 16 GB cards (12 Dec 2026): its weights leave ~1.66 GB a card (q4e stores its Q6_K experts without a pad):
# one conversation of 262,144 positions in two tiers, chunks of 1024 for the read and ~37,700 positions cached on the cards; 524,288
# positions do not fit beside the window graphs and the reader. Cards with more memory can raise --max-context in the written config
Q5_MAX_CONTEXT = "262144"


def display_cards(cards):
    """The listed cards that drive a display (nvidia-smi's display_active), or none if it cannot be asked.
    A card with a display has ~0.9 GB less for the engine's K/V; the q4e 768k profile then needs a smaller keep tier."""
    if not shutil.which("nvidia-smi"):
        return set()
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,display_active", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return set()
    on = set()
    for line in out.splitlines():
        try:
            i, v = (x.strip() for x in line.split(","))
            if v.lower() == "enabled":
                on.add(int(i))
        except ValueError:
            continue
    return {int(c) for c in cards if c.strip().isdigit()} & on


def other_cards(cards):
    """The names of the listed cards that are not a Tesla P100 (none if nvidia-smi cannot be asked)."""
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    names = dict(x.split(", ", 1) for x in out.splitlines() if ", " in x)
    return [names[c] for c in (c.strip() for c in cards) if c in names and "P100" not in names[c]]


def writing_before_30_dec(cfg, one_chat):
    """q4e's two templates write with 404 Engine's kernels and up to seven drafts since 30 Dec 2026 (docs/Q4E.md, "The writing kernels of 404 Engine").
    That was checked on two P100 with UD-Q4_K_XL (the abliterated one too): other cards and weights keep the settings they were measured with."""
    for k in ("Q4E_ON", "Q4E_COUPLE", "Q4E_DRAFT_RATE"):
        cfg["env"].pop(k, None)
    for k, v in (("--spec", "2"), ("--lookup", "15")):
        cfg["args"][cfg["args"].index(k) + 1] = v
    if one_chat:
        cfg["env"]["Q4E_KV_KEEP_TIER_MIB"] = "1870"


def pictures_on_the_cpu(cfg):
    """q4e's own picture encoder (docs/Q4E.md, "Pictures") has run on two P100 only: other cards get strata-vision on the CPU, as before 31 Dec 2026
    (to try it there, put the three keys into the written config). So does UD-Q5_K_XL: the encoder works in the memory of the read's chunk, and
    a chunk of 1,024 tokens has too little for a screenshot."""
    for k in ("engine", "prep"):
        cfg.get("vision", {}).pop(k, None)
    cfg["env"].pop("Q4E_VIT", None)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", required=True)
    ap.add_argument("--model", choices=sorted(MODELS), default="iq3_s")
    ap.add_argument("--engine", choices=["split", "q4e"],
                    help="q4e (the default for --model qwen4_35b), our own engine (engine-q4e/, bash engine-q4e/build.sh; "
                         "docs/Q4E.md); split (the default for the other models): strata-split-2")
    ap.add_argument("--mtp", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--vision-exe")
    ap.add_argument("--pictures-gpu", action="store_true",
                    help="the picture encoder on the first card of --gpu only while pictures come (--vram-elastic; docs/GUIDE.md, "
                         "\"Pictures on a card\")")
    ap.add_argument("--cpu-experts", action="store_true",
                    help="FNX_CPU_EXPERTS=1: a window's experts that are not in VRAM computed on the CPU (--model q4_k_xl, 96 GB mode; "
                         "not bit-exact, and not repeatable run to run; docs/GUIDE.md, \"Missing experts on the CPU\")")
    ap.add_argument("--logs", default="/var/tmp")
    ap.add_argument("--route-prior", default="0")
    ap.add_argument("--draft-vocab", help="another draft vocabulary (default engine/data/draft_vocab_sl.bin)")
    ap.add_argument("--exe", help="the engine (default build/split/strata-split-2; with --ram 32, and --ram 64 with q4_k_xl, "
                                  "build-32g/split/strata-split-2)")
    ap.add_argument("--gpu", default="0,1")
    ap.add_argument("--ram", choices=["96", "64", "32"], default="96",
                    help="64: the 64 GB mode (README, \"64 GB of RAM\"; with q4_k_xl docs/GUIDE.md, \"UD-Q4_K_XL on 64 GB\"); "
                         "32: the 32 GB mode (--model q4_k_xl with --coder or --fast; docs/GUIDE.md, \"32 GB of RAM\")")
    ap.add_argument("--ssd-ram-gib", type=float,
                    help="the RAM tier of the low-RAM engine, at most GiB a card (FNX_SSD_RAM_GIB; default 9.5 with --ram 32, "
                         "25 with --ram 64 --model q4_k_xl)")
    ap.add_argument("--coder", action="store_true", help="only the Coder release's experts (README, \"Coder\")")
    ap.add_argument("--fast", action="store_true",
                    help="the fast UD-Q4_K_XL: Coder mask, FNX_ROUTE_PRIOR=1.0, FNX_ONEHOP=2 (lossy; docs/GUIDE.md, \"Fast UD-Q4_K_XL\")")
    ap.add_argument("--one-chat", action="store_true", help="with --engine q4e: one conversation at a time (reads faster)")
    ap.add_argument("--tables-pin", action="store_true",
                    help="with --engine q4e: Q4E_TABLES_PIN=1, PLE's table page-locked (setup.sh: with 64 GB of RAM or less)")
    ap.add_argument("--quant", choices=sorted(QWEN4_QUANTS), default="q4_k_xl",
                    help="--model qwen4_35b on q4e: q4_k_xl (default), q5_k_xl (one chat, 262,144 positions on 16 GB cards), "
                         "q3_k_xl (Unsloth's UD-Q3_K_XL) or abliterated (SC117's abliterated UD-Q4_K_XL; docs/Q4E.md, \"Other weights\")")
    ap.add_argument("--template", help="another template than the model's")
    ap.add_argument("--p5000", action="store_true",
                    help="two Quadro P5000 (sm_61): FNX_PF_F16ACC=0 (GP104's FP16 runs at 1/64 of its FP32 rate), --lookup 3 and "
                         "FNX_READ_WINDOWS=32 (windows over four rows cost more than they pay)")
    ap.add_argument("--q4e-pf-dp4a", type=int, choices=[0, 1, 2], default=0,
                    help="with --engine q4e --p5000: Q4E_PF_DP4A (default 0, off, lossy against the f32 prompt path). 2: the "
                         "experts' 32-token prompt products on int8 activations and native DP4A, Dense8/HcUp stay f32 "
                         "(recommended first: less lossy); 1: Dense8 and HcUp on DP4A too (faster, larger loss)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    if float(a.route_prior) < 0:
        sys.exit("--route-prior: 0 or more")
    if a.ram == "64" and a.model == "edge0":
        sys.exit("--ram 64: not with --model edge0 (its profile needs 96 GB)")
    if a.ram == "64" and a.fast:
        sys.exit("--ram 64: the exact UD-Q4_K_XL only; the fast profile below 96 GB is --ram 32 (it runs on 64 GB too)")
    if a.ram == "32" and not (a.model == "q4_k_xl" and (a.coder or a.fast)):
        sys.exit("--ram 32: only with --model q4_k_xl and --coder or --fast (the Coder's experts fit, the full model's do not; "
                 "docs/GUIDE.md, \"32 GB of RAM\")")
    low = a.ram == "32" or (a.ram == "64" and a.model == "q4_k_xl")   # the low-RAM engine (build.sh --32g, FNX_SSD_EXPERTS)
    if a.ssd_ram_gib is None:
        a.ssd_ram_gib = 9.5 if a.ram == "32" else 25.0
    elif not low:
        sys.exit("--ssd-ram-gib: only with --ram 32, or --ram 64 --model q4_k_xl")
    if not 1 <= a.ssd_ram_gib <= 64:
        sys.exit("--ssd-ram-gib: GiB a card, 1 to 64")
    if a.coder and a.model == "edge0":
        sys.exit("--coder: not with --model edge0 (the Coder's list names Flash-Next's experts, not Edge0's latent ones)")
    if a.fast and a.model != "q4_k_xl":
        sys.exit("--fast: only with --model q4_k_xl (the settings were measured on UD-Q4_K_XL only)")
    if a.fast and a.route_prior != "0":
        sys.exit("--fast sets FNX_ROUTE_PRIOR=1.0 itself: leave --route-prior out")
    cards = a.gpu.split(",")
    if len(cards) != 2 or not all(c.strip().isdigit() for c in cards) or cards[0].strip() == cards[1].strip():
        sys.exit("--gpu: two different card numbers, e.g. 0,1")
    template, files = MODELS[a.model]
    if a.engine is None:   # Qwen4-35B-A3B on q4e unless --engine split
        a.engine = "q4e" if a.model == "qwen4_35b" else "split"
    if a.one_chat and a.engine != "q4e":
        sys.exit("--one-chat: with --engine q4e only")
    if a.tables_pin and a.engine != "q4e":
        sys.exit("--tables-pin: with --engine q4e only")
    if a.q4e_pf_dp4a and not (a.engine == "q4e" and a.p5000):
        sys.exit("--q4e-pf-dp4a: with --engine q4e and --p5000 only (the sm_61 P5000 build's Q4E_PF_DP4A)")
    if a.engine == "q4e":   # Qwen4-35B-A3B on q4e: its own template and build (pictures: the same encoder, --vision)
        if a.model != "qwen4_35b":
            sys.exit("--engine q4e: only with --model qwen4_35b")
        template = "qwen4-35b-q4e-768k-one.template.json" if a.one_chat else "qwen4-35b-q4e-768k.template.json"
        if a.quant == "q5_k_xl":   # one conversation anyway: the four-chat template without its extra slots (below)
            template = "qwen4-35b-q4e-768k.template.json"
        if not a.exe:
            a.exe = str(RELEASE / "engine-q4e" / ("build-p5000" if a.p5000 else "build") / "q4e")
    if a.quant != "q4_k_xl" and a.engine != "q4e":
        sys.exit("--quant: with --model qwen4_35b on --engine q4e only")
    if a.model == "qwen4_35b":
        # measured with the 96 GB mode, both cards' experts in VRAM, no CPU path, the picture encoder on the CPU
        # (docs/QWEN4-35B.md)
        if low or a.ram != "96" or a.cpu_experts or a.coder or a.fast or a.pictures_gpu or float(a.route_prior) != 0:
            sys.exit("--model qwen4_35b: the default mode only (no --ram, --cpu-experts, --coder, --fast, --pictures-gpu, --route-prior)")
    if not a.exe:   # the low-RAM modes have an engine of their own (build.sh --32g); Qwen4-35B-A3B its own (MODEL=q35)
        a.exe = str(RELEASE / ("build-32g" if low else "build-q35" if a.model == "qwen4_35b" else "build") / "split" / "strata-split-2")
    values = {"{{RELEASE}}": str(RELEASE), "{{EXE}}": str(Path(a.exe).resolve()),
              "{{MODELS}}": str(Path(a.models).resolve()), "{{MTP}}": str(Path(a.mtp).resolve()),
              "{{TOKENIZER}}": str(Path(a.tokenizer).resolve()), "{{LOGS}}": str(Path(a.logs).resolve()),
              "{{VISION_EXE}}": str(Path(a.vision_exe).resolve()) if a.vision_exe else "", "{{ROUTE_PRIOR}}": a.route_prior,
              "{{Q4E_VIS}}": str(Path(a.exe).resolve().parent / ("q4e_vis.exe" if sys.platform == "win32" else "q4e_vis"))}   # beside q4e: engine-q4e/build.sh (build-win.bat on Windows) makes both

    def fill(x):
        if isinstance(x, str):
            for k, v in values.items():
                x = x.replace(k, v)
            return x
        if isinstance(x, list):
            return [fill(v) for v in x]
        if isinstance(x, dict):
            return {k: fill(v) for k, v in x.items()}
        return x

    cfg = fill(json.loads(Path(a.template or HERE / template).read_text(encoding="utf-8")))
    if a.engine == "q4e" and not a.template:
        others = other_cards(cards)
        if a.p5000 or others or a.quant in ("q3_k_xl", "q5_k_xl"):
            writing_before_30_dec(cfg, "-one." in template)
            if others and not a.p5000:
                print(f"fill_profile: {', '.join(sorted(set(others)))}: written with the settings from before 30 Dec 2026 "
                      "(the new writing kernels are checked on two Tesla P100 only)", file=sys.stderr)
        if a.p5000 or others or a.quant == "q5_k_xl":
            pictures_on_the_cpu(cfg)
    if a.engine == "q4e" and a.quant != "q4_k_xl":
        name, cfg["model_name"] = QWEN4_QUANTS[a.quant]
        files = [name.format(i) for i in (1, 2)]
        q4 = QWEN4_QUANTS["q4_k_xl"][0].format(1)
        cfg["args"] = [x.replace(q4, files[0]) for x in cfg["args"]]
        if "vision" in cfg:
            cfg["vision"]["model"] = cfg["vision"]["model"].replace(q4, files[0])
    if a.engine == "q4e" and a.quant == "q5_k_xl":
        # 12 Dec 2026, two P100 16 GB: one conversation of 262,144 positions (two tiers), the read in chunks of 1024, 1000 MiB kept a
        # card for the window graphs, the drafter and the reader
        cfg["args"][cfg["args"].index("--max-context") + 1] = Q5_MAX_CONTEXT
        if "--batch" in cfg["args"]:
            i = cfg["args"].index("--batch")
            del cfg["args"][i:i + 2]
        for k in ("Q4E_SLOT_CTX", "Q4E_KV_MIN_CACHE", "Q4E_KV_KEEP_MIB"):
            cfg["env"].pop(k, None)
        cfg["env"]["Q4E_PF_CHUNK"] = "1024"
        cfg["env"]["Q4E_KV_KEEP_TIER_MIB"] = "1000"
    if a.engine == "q4e" and a.quant == "q3_k_xl" and "--batch" in cfg["args"]:
        # 12 Dec 2026: UD-Q3_K_XL leaves 2.8 GB more a card, so the four-chat config reads in chunks of 4096 too (36k read 1,727 ->
        # 1,820 tok/s) and still keeps ~191,000 positions on the cards
        cfg["env"]["Q4E_PF_CHUNK"] = "4096"
        cfg["env"]["Q4E_KV_KEEP_TIER_MIB"] = "2250"
    if a.tables_pin:
        # 30 Dec 2026, two P100 and 48 GB of RAM (#131): while the weights were read the kernel had swapped part of the table out.
        # Pinned: the first long read 1,477 instead of 1,066-1,071 tok/s, writing 228-231 instead of 162-181
        cfg["env"]["Q4E_TABLES_PIN"] = "1"
    cfg["gpu"] = ",".join(c.strip() for c in cards)
    if a.p5000 and a.engine == "q4e":
        # q4e's sm_61 prompt path is selected at compile time (engine-q4e/build.sh --p5000), and its windows are f32 already:
        # the main engine's FNX_P5000_* switches do not exist here, and its --lookup 3 (16-row verify windows) does not apply.
        # A card that drives a display has ~0.9 GB less free: the 768k profile's 20,480-position cache plus the template's 1500 MiB
        # keep tier then do not fit (the engine refuses to start). 900 MiB leaves the chunked reader's buffers and one slot; a
        # headless machine keeps 1500 and the extra slots (docs/Q4E.md, "Two Quadro P5000 16 GB").
        if display_cards([c.strip() for c in cards]):
            cfg["env"]["Q4E_KV_KEEP_TIER_MIB"] = "900"
        # lossy opt-in (default 0): 2 is the recommended first step (experts only, Dense8/HcUp stay f32)
        cfg["env"]["Q4E_PF_DP4A"] = str(a.q4e_pf_dp4a)
    elif a.p5000:
        # GP104 (Quadro P5000): f16 products run at 1/64 of f32, so the P100 profile's f16-accumulating dense path is poison
        # there; the engine's sm_61 dense path dequantizes to f32 and uses SGEMM whichever way this is set (docs/GUIDE.md)
        cfg["env"]["FNX_PF_F16ACC"] = "0"
        # the M40 port's lesson on the same cards (docs/GUIDE.md, "Two Quadro P5000 16 GB"): a 16-row verify window costs about
        # three times an 8-row one, and the f32 row kernels' 5-lanes-a-row form (T <= 4) is the fast one; --lookup 3 keeps
        # lookup windows at four rows. Prompts over 32 rows take the prompt path (SGEMM) instead of the row kernels.
        # Edits with 15 rows: 39.5 / 38.8 tok/s; with 3: 58.9 / 60.9 (docs/GUIDE.md, "Two Quadro P5000 16 GB")
        cfg["args"][cfg["args"].index("--lookup") + 1] = "3"
        cfg["env"]["FNX_READ_WINDOWS"] = "32"
    if a.draft_vocab:
        cfg["args"][cfg["args"].index("--draft-vocab") + 1] = str(Path(a.draft_vocab).resolve())
    if not a.vision_exe:
        cfg.pop("vision", None)
        cfg["env"].pop("Q4E_VIT", None)
        if "--vision" in cfg["args"]:
            cfg["args"].remove("--vision")
    if a.pictures_gpu:
        if not a.vision_exe:
            sys.exit("--pictures-gpu needs --vision-exe")
        if a.ram != "96":
            sys.exit("--pictures-gpu: measured with the 96 GB mode only (README, docs/GUIDE.md \"Pictures on a card\")")
        # 21 Nov 2026 (docs/GUIDE.md, "Pictures on a card"): the encoder on the first of the engine's cards while pictures come;
        # the engine lends each card's coldest expert slots to the driver for it (--vram-elastic), and takes them back 120 s
        # after the last picture. cuda_device is numbered as nvidia-smi numbers the cards, as "gpu" is
        cfg["vram_elastic"] = True
        cfg["vision"].update({"gpu": True, "cuda_device": int(cards[0]), "elastic": True, "elastic_mib": 1623,
                              "elastic_idle_s": 120})
    if a.ram == "64" and a.model == "q4_k_xl":
        # the exact UD-Q4_K_XL's 64 GB mode of 19 Nov 2026 (docs/GUIDE.md, "UD-Q4_K_XL on 64 GB"): the profile's own settings
        # (lambda 0, 524,288 positions) on the low-RAM engine; no expert pinned in RAM, the experts the cards do not hold (52.1 GiB)
        # in a RAM tier of at most --ssd-ram-gib a card (sized by need) and in the model's files; a prompt ring of two layers;
        # parked conversations get 1000 MiB
        cfg["env"]["FNX_SSD_EXPERTS"] = "1"
        cfg["env"]["FNX_SSD_RAM_GIB"] = f"{a.ssd_ram_gib:g}"
        cfg["env"]["FNX_SSD_AHEAD"] = "1"
        cfg["env"].pop("FNX_EXPERT_DYN_GIB", None)
        cfg["args"][cfg["args"].index("--conversation-cache-mib") + 1] = "1000"
    elif a.ram == "64":
        # the lookup table read through the page cache, only the coldest 13 GiB of the experts in VRAM with a RAM copy; at 524,288
        # positions the K/V pool would need nearly every expert slot, so the trained 262,144 (no YaRN) and a smaller conversation cache
        cfg["env"]["FNX_PLE_RAM"] = "0"
        cfg["env"]["FNX_EXPERT_DYN_GIB"] = "13"
        cfg["args"][cfg["args"].index("--max-context") + 1] = "262144"
        cfg["args"][cfg["args"].index("--conversation-cache-mib") + 1] = "2000"
        for k in ("FNX_ROPE_SCALE", "FNX_YARN_ORIG_CTX"):
            cfg["env"].pop(k)
    if a.cpu_experts:
        # 22 Nov 2026 (docs/GUIDE.md, "Missing experts on the CPU"): the engine turns FNX_NUMA_EXPERTS on with it
        if a.model != "q4_k_xl":
            sys.exit("--cpu-experts: with --model q4_k_xl only (the CPU path has decoders for Q4_K, Q5_K, Q5_1, Q8_0 and IQ4_NL experts, "
                     "not for IQ3_S or Edge0's)")
        if low or a.ram != "96":
            sys.exit("--cpu-experts: the default 96 GB mode only (it needs every routed expert's copy in RAM)")
        cfg["env"]["FNX_CPU_EXPERTS"] = "1"
    if a.coder or a.fast:
        cfg["env"]["FNX_EXPERT_MASK"] = str(RELEASE / "engine" / "data" / "coder_mask.txt")
    if a.fast:
        # our fast profile of 19 Nov 2026 (docs/GUIDE.md, "Fast UD-Q4_K_XL"): λ 1.0 prefers the experts already on the cards
        # (higher was no faster), FNX_ONEHOP=2 sums the two cards' halves in one pass
        cfg["env"]["FNX_ROUTE_PRIOR"] = "1.0"
        cfg["env"]["FNX_ONEHOP"] = "2"
    if a.ram == "32":
        # the 32 GB mode of 19 Nov 2026 (docs/GUIDE.md, "32 GB of RAM"; with --coder alone measured on 21 Nov): no expert pinned in
        # RAM; the Coder's experts the cards do not hold sit in a RAM tier of --ssd-ram-gib a card, the rest is read from the
        # model's files; the prompt path borrows no more expert slots than it uses (2700 of 4096 MiB), and parked conversations
        # get 1500 MiB. Where an expert's bytes come from does not change what is computed: λ stays the profile's
        cfg["env"]["FNX_SSD_EXPERTS"] = "1"
        cfg["env"]["FNX_SSD_RAM_GIB"] = f"{a.ssd_ram_gib:g}"
        cfg["env"]["FNX_PF_TAIL_MIB"] = "2700"
        cfg["env"].pop("FNX_EXPERT_DYN_GIB", None)
        cfg["args"][cfg["args"].index("--conversation-cache-mib") + 1] = "1500"
    if a.model == "q4_k_xl" and (low or a.ram != "96" or a.coder or a.fast or a.cpu_experts or a.pictures_gpu
                                 or float(a.route_prior) != 0):
        # 30 Nov 2026 (docs/GUIDE.md, "Faster writing for UD-Q4_K_XL"): FNX_CLOCK_K=3, FNX_QSA_STAGE=1 and every expert on the
        # cards dynamic (FNX_EXPERT_DYN_GIB=20.16 beside FNX_EXPERT_RAM_GIB=51.571) were measured with the exact 96 GB profile
        # only (λ 0, all experts, no CPU path, the picture encoder off the cards). Every other mode keeps the settings it was
        # measured with; with λ above 0 which experts sit on the cards also changes the picks. The same holds for Keoian's
        # FNX_DRAFT_STOP_ISO (#13), on by default since 30 Nov in the exact 96 GB profile only, and for FNX_PF_STAGE_USED
        # (docs/GUIDE.md, "Short reads copy only the experts they pick"), on there since 2 Dec
        for k in ("FNX_CLOCK_K", "FNX_QSA_STAGE", "FNX_DRAFT_STOP_ISO", "FNX_PF_STAGE_USED"):
            cfg["env"].pop(k, None)
        cfg["env"]["FNX_EXPERT_RAM_GIB"] = "52.071"
        if "FNX_EXPERT_DYN_GIB" in cfg["env"]:
            cfg["env"]["FNX_EXPERT_DYN_GIB"] = "18.430"
    if a.model == "q4_k_xl" and a.draft_vocab:
        # the stop rule's tables were fit with the Slovenian draft vocabulary (docs/GUIDE.md, "The learned stop rule"): another
        # vocabulary keeps the length planner
        cfg["env"].pop("FNX_DRAFT_STOP_ISO", None)

    native =Path(cfg["args"][cfg["args"].index("--native") + 1])
    need = [str(native.with_name(f)) for f in files] + [
            cfg["args"][cfg["args"].index("--draft-vocab") + 1],
            cfg["tokenizer"] + "/vocab.json", cfg["tokenizer"] + "/chat_template.jinja", cfg["exe"]]
    if "FNX_EXPERT_PROFILE" in cfg["env"]:   # not q4e's
        need.append(cfg["env"]["FNX_EXPERT_PROFILE"])
    mtp = cfg["args"][cfg["args"].index("--mtp") + 1]
    if mtp != "nextn":   # Qwen4-35B-A3B's draft layer is the GGUF's own: no runtime folder
        need += [mtp + "/dense.bin", mtp + ("/experts-q4_0.bin" if cfg["env"].get("FNX_MTP_EXPERTS") == "q4_0" else "/experts.bin")]
    if "vision" in cfg:
        need += [cfg["vision"][k] for k in ("exe", "mmproj", "prep") if k in cfg["vision"]]
    if "FNX_EXPERT_MASK" in cfg["env"]:
        need.append(cfg["env"]["FNX_EXPERT_MASK"])
    if "FNX_LATENT_PLE" in cfg["env"]:
        need.append(cfg["env"]["FNX_LATENT_PLE"])
    if "FNX_DRAFT_STOP_ISO" in cfg["env"]:
        need.append(cfg["env"]["FNX_DRAFT_STOP_ISO"])
    missing = [p for p in need if not Path(p).exists()]
    if missing:
        sys.exit("missing, nothing written:\n  " + "\n  ".join(missing))
    Path(a.out).write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {a.out} ({a.model}{', engine q4e' if a.engine == 'q4e' else ''}{', ' + a.quant if a.quant != 'q4_k_xl' else ''}, FNX_ROUTE_PRIOR={cfg['env'].get('FNX_ROUTE_PRIOR', '-')}, pictures {('on card ' + str(cfg['vision'].get('cuda_device', 0)) + ' while they come' if cfg['vision'].get('elastic') else 'on') if 'vision' in cfg else 'off'}, "
          f"{'64' if a.model == 'qwen4_35b' else a.ram} GB of RAM{f' (a RAM tier of at most {a.ssd_ram_gib:g} GiB a card)' if low else ''}"
          f"{', the Coder experts' if a.coder and not a.fast else ''}"
          f"{', FAST (lossy: Coder mask, λ 1.0, FNX_ONEHOP=2)' if a.fast else ''}"
          f"{', CPU EXPERTS (FNX_CPU_EXPERTS=1: not bit-exact, not repeatable run to run)' if a.cpu_experts else ''})")


if __name__ == "__main__":
    main()
