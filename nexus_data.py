import argparse, glob, json, os, random, re, urllib.request
from collections import defaultdict
from typing import List
import numpy as np
WORK="nexus_work"
PAD, EOS, USER, ASSIST=0,1,2,3
SPECIAL=["<|pad|>","<|eos|>","<|user|>","<|assistant|>"]
def P(*parts): return os.path.join(WORK,*parts)
RAW="https://raw.githubusercontent.com/mitre/cti/master"
SOURCES={"attack_enterprise":RAW+"/enterprise-attack/enterprise-attack.json","attack_mobile":RAW+"/mobile-attack/mobile-attack.json","attack_ics":RAW+"/ics-attack/ics-attack.json","capec":RAW+"/capec/2.1/stix-capec.json"}
KEV_URL="https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"
CIT=re.compile(r"\(Citation:[^)]*\)")
LINK=re.compile(r"\[([^\]]+)\]\([^)]*\)")
TAG=re.compile(r"</?(code|b|i|br)\s*/?>")

def sanitize(t: str) -> str:
    return t.replace("<|", "< |")

def clean(t: str) -> str:
    t = CIT.sub("", t or "")
    t = LINK.sub(r"\1", t)
    t = TAG.sub("", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return sanitize(t.strip())

def trim(text: str, n: int) -> str:
    text = text.strip()
    if len(text) <= n:
        return text
    cut = text[:n]
    k = max(cut.rfind(". "), cut.rfind(".\n"))
    return cut[: k + 1] if k > n * 0.4 else cut.rstrip() + "..."

def fetch_json(url, cache_name):
    path = P("cache", cache_name)
    try:
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            print(f"downloading {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(path, "wb") as f:
                f.write(r.read())
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"  [warn] could not load {cache_name}: {e}")
        return None

def ext_id(o):
    for r in o.get("external_references", []):
        if "external_id" in r:
            return r["external_id"]
    return ""

def parse_stix(objs):
    objs = [o for o in objs if not o.get("revoked") and not o.get("x_mitre_deprecated")]
    by_id = {o["id"]: o for o in objs}
    mitig, uses = defaultdict(list), defaultdict(list)
    for r in objs:
        if r.get("type") != "relationship":
            continue
        s, t = by_id.get(r["source_ref"]), by_id.get(r["target_ref"])
        if not s or not t:
            continue
        rt = r["relationship_type"]
        if rt == "mitigates" and s["type"] == "course-of-action" and t["type"] == "attack-pattern":
            mitig[t["id"]].append((s, clean(r.get("description", ""))))
        elif rt == "uses" and s["type"] == "intrusion-set" and t["type"] == "attack-pattern":
            uses[s["id"]].append(t)

    rng = random.Random(0)
    docs, pairs = [], []
    for o in objs:
        ty, name = o.get("type"), o.get("name")
        desc = clean(o.get("description", ""))
        if not name or not desc:
            continue
        eid = ext_id(o)
        tag = f" ({eid})" if eid else ""

        if ty == "attack-pattern":
            tactics = [p["phase_name"].replace("-", " ").title() for p in o.get("kill_chain_phases", [])]
            plats = o.get("x_mitre_platforms", [])
            ms = mitig.get(o["id"], [])
            det = clean(o.get("x_mitre_detection", ""))
            doc = f"Technique {eid}: {name}\n"
            if tactics:
                doc += "Tactic: " + ", ".join(tactics) + "\n"
            if plats:
                doc += "Platforms: " + ", ".join(plats) + "\n"
            doc += "\n" + desc + "\n"
            mit_lines = []
            for m, d in ms[:8]:
                mit_lines.append(f"- {m['name']} ({ext_id(m)}): "
                                 + trim(d or clean(m.get("description", "")), 350))
            if mit_lines:
                doc += "\nMitigations:\n" + "\n".join(mit_lines) + "\n"
            if det:
                doc += "\nDetection: " + trim(det, 1200) + "\n"
            docs.append(doc)

            pairs.append((rng.choice([f"What is {name}{tag}?", f"Explain {name}{tag}.",
                                      f"Describe the {name} technique."]), trim(desc, 900)))
            if eid:
                pairs.append((f"What is {eid}?", f"{eid} is {name}. " + trim(desc, 600)))
            if tactics:
                tt = " and ".join(tactics)
                pairs.append((rng.choice([f"Which tactic does {name} belong to?",
                                          f"What tactic is {name} associated with?"]),
                              f"{name}{tag} is associated with the {tt} tactic."))
            if plats:
                pairs.append((f"Which platforms does {name} affect?",
                              f"{name}{tag} targets: {', '.join(plats)}."))
            if mit_lines:
                pairs.append((rng.choice([f"How can I mitigate {name}?",
                                          f"How do I defend against {name}{tag}?"]),
                              "Recommended mitigations:\n" + "\n".join(mit_lines[:5])))
            if det:
                pairs.append((f"How can {name} be detected?", trim(det, 900)))

        elif ty == "intrusion-set":
            aliases = [a for a in o.get("aliases", []) if a != name]
            techs = uses.get(o["id"], [])
            tl = [f"{t['name']} ({ext_id(t)})" for t in techs[:15]]
            doc = f"Threat group {eid}: {name}\n"
            if aliases:
                doc += "Aliases: " + ", ".join(aliases) + "\n"
            doc += "\n" + desc + "\n"
            if tl:
                doc += "\nTechniques used: " + "; ".join(tl) + "\n"
            docs.append(doc)
            ans = trim(desc, 800)
            if aliases:
                ans += " It is also known as " + ", ".join(aliases[:5]) + "."
            pairs.append((rng.choice([f"Who is {name}?", f"What is the threat group {name}?"]), ans))
            if tl:
                pairs.append((f"Which techniques does {name} use?",
                              f"{name} is known to use: " + "; ".join(tl[:12]) + "."))

        elif ty in ("malware", "tool"):
            docs.append(f"{ty.title()} {eid}: {name}\n\n{desc}\n")
            pairs.append((rng.choice([f"What is {name}?", f"Tell me about the {ty} {name}."]),
                          trim(desc, 900)))

        elif ty == "course-of-action":
            docs.append(f"Mitigation {eid}: {name}\n\n{desc}\n")
            pairs.append((f"What is the {name} mitigation{tag}?", trim(desc, 900)))
    return docs, pairs

def parse_kev(j):
    docs, pairs = [], []
    for v in j.get("vulnerabilities", []):
        cve = v.get("cveID", "")
        text = (f"{cve} ({v.get('vulnerabilityName', '')}) affects {v.get('vendorProject', '')} "
                f"{v.get('product', '')}. {v.get('shortDescription', '')} Required action: "
                f"{v.get('requiredAction', '')} CISA added it to the Known Exploited "
                f"Vulnerabilities catalog on {v.get('dateAdded', '')}.")
        text = clean(text)
        docs.append(text)
        pairs.append((f"What is {cve}?", text))
        pairs.append((f"Is {cve} actively exploited?",
                      f"Yes. {cve} is in CISA's Known Exploited Vulnerabilities catalog "
                      f"(added {v.get('dateAdded', '')}), meaning exploitation in the wild has "
                      f"been observed. Required action: {clean(v.get('requiredAction', ''))}"))
    return docs, pairs

def chunk_text(t: str, n: int = 3000) -> List[str]:
    out, cur = [], ""
    for para in re.split(r"\n\s*\n", t):
        if len(cur) + len(para) > n and cur:
            out.append(cur.strip())
            cur = ""
        cur += para + "\n\n"
    if cur.strip():
        out.append(cur.strip())
    return [sanitize(c) for c in out]

def first_key(d, keys):
    for k in keys:
        if k in d and isinstance(d[k], str) and d[k].strip():
            return d[k].strip()
    return None

def collect_cyber(a):
    docs, pairs = [], []
    for name, url in SOURCES.items():
        j = fetch_json(url, name + ".json")
        if j and "objects" in j:
            d, p = parse_stix(j["objects"])
            print(f"  {name}: {len(d)} docs, {len(p)} QA pairs")
            docs += d
            pairs += p
    j = fetch_json(KEV_URL, "kev.json")
    if j:
        d, p = parse_kev(j)
        print(f"  CISA KEV: {len(d)} docs, {len(p)} QA pairs")
        docs += d
        pairs += p


    for path in glob.glob("data/raw/**/*", recursive=True):
        if os.path.isfile(path) and path.lower().endswith((".txt", ".md")):
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                docs += chunk_text(f.read())

    for path in glob.glob("data/sft/**/*.jsonl", recursive=True):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                q = first_key(d, ["instruction", "question", "prompt", "input"])
                r = first_key(d, ["response", "answer", "completion", "output"])
                if q and r:
                    pairs.append((sanitize(q), sanitize(r)))

    if a.sft_hf:
        from datasets import load_dataset
        ds = load_dataset(a.sft_hf, split="train")
        n = 0
        for row in ds:
            q, r = row.get(a.sft_q), row.get(a.sft_a)
            if isinstance(q, str) and isinstance(r, str) and q.strip() and r.strip():
                pairs.append((sanitize(q.strip()), sanitize(r.strip())))
                n += 1
        print(f"  HF {a.sft_hf}: {n} pairs")
    return docs, pairs

def load_general(mb: float) -> List[str]:
    if mb <= 0:
        return []
    out, total = [], 0
    try:
        from datasets import load_dataset
        print(f"streaming ~{mb:.0f}MB of general English text (fineweb-edu) ...")
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT",
                          split="train", streaming=True)
        for ex in ds:
            t = ex["text"]
            out.append(sanitize(t))
            total += len(t)
            if len(out) % 5000 == 0:
                print(f"  {total / 1e6:.0f}MB")
            if total >= mb * 1e6:
                break
    except Exception as e:
        print(f"  [warn] general text unavailable ({e}). Training only on cyber text "
              f"will overfit badly - fix this or add data in data/raw/.")
    return out

def cmd_prep(a):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    os.makedirs(P(), exist_ok=True)
    random.seed(0)

    print("collecting cybersecurity data ...")
    cyber, pairs = collect_cyber(a)
    if not cyber:
        raise RuntimeError("No cybersecurity text collected (downloads failed and data/raw is empty).")
    general = load_general(a.general_mb)
    print(f"cyber docs: {len(cyber):,} | general docs: {len(general):,} | SFT pairs: {len(pairs):,}")

    with open(P("sft_pairs.jsonl"), "w", encoding="utf-8") as f:
        for q, r in pairs:
            f.write(json.dumps({"instruction": q, "response": r}) + "\n")


    print("training BPE tokenizer ...")

    def tok_iter():
        yield from cyber
        total = 0
        for g in general:
            yield g
            total += len(g)
            if total > 60e6:
                break

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=a.vocab, special_tokens=SPECIAL,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  show_progress=True)
    tok.train_from_iterator(tok_iter(), trainer=trainer)
    assert tok.token_to_id("<|pad|>") == PAD and tok.token_to_id("<|eos|>") == EOS
    assert tok.token_to_id("<|user|>") == USER and tok.token_to_id("<|assistant|>") == ASSIST
    tok.save(P("tokenizer.json"))
    assert tok.get_vocab_size() < 65536


    def encode_docs(docs):
        out = []
        for i in range(0, len(docs), 512):
            for e in tok.encode_batch(docs[i:i + 512]):
                out.append(np.array(e.ids + [EOS], dtype=np.uint16))
        return out

    print("tokenizing ...")
    cyber_ids = encode_docs(cyber)
    gen_ids = encode_docs(general)
    random.shuffle(cyber_ids)
    random.shuffle(gen_ids)
    nvc, nvg = max(1, int(0.01 * len(cyber_ids))), int(0.005 * len(gen_ids))
    val = cyber_ids[:nvc] + gen_ids[:nvg]
    train = cyber_ids[nvc:] * a.cyber_repeat + gen_ids[nvg:]
    random.shuffle(train)
    random.shuffle(val)
    train_arr, val_arr = np.concatenate(train), np.concatenate(val)
    train_arr.tofile(P("train.bin"))
    val_arr.tofile(P("val.bin"))
    n_cyber = sum(len(x) for x in cyber_ids[nvc:]) * a.cyber_repeat
    print(f"train tokens: {len(train_arr):,} ({100 * n_cyber / len(train_arr):.0f}% cyber, "
          f"repeated x{a.cyber_repeat}) | val tokens: {len(val_arr):,} | vocab {tok.get_vocab_size()}")
if __name__=="__main__":
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--vocab",type=int,default=8192); p.add_argument("--general_mb",type=float,default=200)
 p.add_argument("--cyber_repeat",type=int,default=6); p.add_argument("--sft_hf",default=None)
 p.add_argument("--sft_q",default="question"); p.add_argument("--sft_a",default="answer")
 cmd_prep(p.parse_args())
