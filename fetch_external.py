"""fetch_external.py: one-off data collection for HW4, run once on your own machine.

1. downloads each company's sec edgar record with your name and email in the user-agent, under 10 requests/second
2. extracts a business description: the pre-listing s-1/f-1 summary for new listings, and item 1 of the
   annual report for established stocks (one filed before 2025-09-01 for historical tests, one before 2026-03-02)
3. embeds the descriptions with two approved models at their pinned revisions, run locally
writes build/external_raw.parquet. it is an input to the final external.parquet, not a file to push.

usage:  pip install requests pandas pyarrow numpy sentence-transformers
        python fetch_external.py --email you@example.com
"""
import argparse, html, os, re, sys, time
import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = {  # approved list in HW4_handout.md, pinned revisions
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", "7dbbc90392e2f80f3d3c277d6e90027e55de9125"),
    "bge": ("BAAI/bge-base-en-v1.5", "70e8c52057794ed37381f7da00a03097927500a7"),
}
FINAL_CUT, HIST_CUT = "2026-03-02", "2025-09-01"
DOC_BYTES = 2_500_000      # read the first 2.5 mb of a filing; the cover, summary and item 1 come early
WORDS = 2500               # words kept per description
_last = [0.0]


def get(sess, url, stream=False):
    # sec asks for fewer than 10 requests per second
    wait = 0.15 - (time.time() - _last[0])
    if wait > 0: time.sleep(wait)
    for attempt in range(4):
        _last[0] = time.time()
        try:
            r = sess.get(url, timeout=60, stream=stream)
            if r.status_code == 200: return r
            print(f"  http {r.status_code} on {url}, retrying")
        except requests.RequestException as e:
            print(f"  {e} on {url}, retrying")
        time.sleep(2 + 3 * attempt)
    raise RuntimeError(f"could not fetch {url}")


def doc_text(sess, url):
    r = get(sess, url, stream=True); buf = b""
    for chunk in r.iter_content(65536):
        buf += chunk
        if len(buf) >= DOC_BYTES: break
    r.close()
    t = buf.decode("utf-8", errors="ignore")
    t = re.sub(r"(?is)<ix:header>.*?</ix:header>", " ", t)
    t = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", t)
    t = re.sub(r"(?s)<[^>]+>", " ", t)
    t = html.unescape(t).replace("\xa0", " ")
    return re.sub(r"\s+", " ", t).strip()


def pick_section(text, patterns):
    # the first matches of a heading are usually the table of contents; keep the match followed by the
    # fewest page numbers and item references, i.e. the real section
    low = text.lower(); best = None
    for pat in patterns:
        for m in re.finditer(pat, low):
            nxt = low[m.end(): m.end() + 3000]
            score = len(re.findall(r"\b\d{1,3}\b", nxt)) + 5 * len(re.findall(r"\bitem\s+\d", nxt))
            if best is None or score < best[0]: best = (score, m.start())
        if best is not None: break
    start = best[1] if best else int(len(text) * 0.1)
    return " ".join(text[start:].split()[:WORDS])


ANNUAL_PATS = [r"item\s*1\s*[\.:\-–—]?\s*business\b",
               r"item\s*4\s*[\.:\-–—]?\s*information\s+on\s+the\s+company", r"\bbusiness\s+overview\b"]
PROSP_PATS = [r"prospectus\s+summary", r"\bsummary\b", r"\boverview\b"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--email", required=True); ap.add_argument("--name", default="Sidhant Jain")
    ap.add_argument("--skip-models", action="store_true")
    a = ap.parse_args()
    sess = requests.Session()
    sess.headers.update({"User-Agent": f"{a.name} {a.email}", "Accept-Encoding": "gzip, deflate"})
    C = pd.read_csv(os.path.join(HERE, "data", "companies.csv"), dtype=str)
    rows = []
    for i, r in enumerate(C.itertuples(), 1):
        cik = r.sec_cik; j = get(sess, f"https://data.sec.gov/submissions/CIK{cik.zfill(10)}.json").json()
        rec = j["filings"]["recent"]
        f = pd.DataFrame({"form": rec["form"], "date": rec["filingDate"], "acc": rec["accessionNumber"], "doc": rec["primaryDocument"]})
        biz = (j.get("addresses") or {}).get("business") or {}
        row = {"stock_id": r.stock_id, "sic": j.get("sic"), "sic_desc": j.get("sicDescription"),
               "inc_state": j.get("stateOfIncorporation") or None, "biz_loc": biz.get("stateOrCountry"),
               "source_url": f"https://data.sec.gov/submissions/CIK{cik.zfill(10)}.json"}
        url = lambda x: f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{x.acc.replace('-', '')}/{x.doc}"
        if r.status == "established":
            for tag, cut in (("final", FINAL_CUT), ("hist", HIST_CUT)):
                ann = f[f.form.isin(["10-K", "20-F", "40-F"]) & (f.date < cut)].sort_values("date")
                if len(ann):
                    x = ann.iloc[-1]; row.update({f"doc_{tag}_form": x.form, f"doc_{tag}_date": x.date, f"doc_{tag}_url": url(x)})
                    row[f"text_{tag}"] = pick_section(doc_text(sess, url(x)), ANNUAL_PATS)
        else:
            reg = f[f.form.isin(["S-1", "F-1", "S-1/A", "F-1/A"])].sort_values("date")
            p = f[f.form.isin(["424B4", "424B1"])].date.min()
            pre = reg[reg.date <= p] if isinstance(p, str) else reg
            if len(pre):
                first, last = pre.iloc[0], pre.iloc[-1]
                row.update({"reg_form": "F-1" if first.form.startswith("F") else "S-1", "first_reg_date": first.date,
                            "last_prelisting_reg_date": last.date, "last_reg_accession": last.acc,
                            "last_reg_doc": last.doc, "first_424b_date": p if isinstance(p, str) else None,
                            "doc_final_form": last.form, "doc_final_date": last.date, "doc_final_url": url(last)})
                row["text_final"] = pick_section(doc_text(sess, url(last)), PROSP_PATS)
                for k in ("form", "date", "url"): row[f"doc_hist_{k}"] = row[f"doc_final_{k}"]
                row["text_hist"] = row["text_final"]   # its own pre-listing prospectus
        rows.append(row)
        print(f"{i}/{len(C)} {r.stock_id} sic {row['sic']} words {len(str(row.get('text_final', '')).split())}", flush=True)
    out = pd.DataFrame(rows)
    os.makedirs(os.path.join(HERE, "build"), exist_ok=True)
    out.to_parquet(os.path.join(HERE, "build", "external_raw.parquet"), index=False)
    print("saved texts; now embedding")
    if not a.skip_models:
        from sentence_transformers import SentenceTransformer
        for key, (repo, rev) in MODELS.items():
            model = SentenceTransformer(repo, revision=rev, device="cpu")
            for tag in ("final", "hist"):
                embs = []
                for t in out[f"text_{tag}"].fillna(""):
                    words = t.split()
                    chunks = [" ".join(words[k:k + 150]) for k in range(0, max(len(words), 1), 150)] or [""]
                    e = model.encode(chunks, normalize_embeddings=True, batch_size=16)
                    v = e.mean(0); embs.append(v / max(np.linalg.norm(v), 1e-12))
                E = pd.DataFrame(np.array(embs), columns=[f"{key}_{tag}_{d}" for d in range(len(embs[0]))])
                out = pd.concat([out, E], axis=1)
            print(f"embedded with {repo} @ {rev[:8]}", flush=True)
        out.to_parquet(os.path.join(HERE, "build", "external_raw.parquet"), index=False)
    print("done:", os.path.join(HERE, "build", "external_raw.parquet"), out.shape)


if __name__ == "__main__":
    main()
