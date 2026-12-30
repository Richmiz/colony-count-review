"""Read only the already exposed V3 predictions. Run from repository root."""
from audit_phase3_errors import load, read
from phase4_risk import entropy_score
from ucqr import binary_auroc, aurc


def main():
    files = load("external-eval-v0.3.0")
    for name in ("adbc", "du", "petite_yeast", "rodrigues"):
        rows = read(files[name + ".csv"])
        ids = sorted(rows)
        labels = [rows[i]["e"] for i in ids]
        k = len(ids)//10
        for method in ("zip_occ_entropy", "tta_std", "tolerance_entropy"):
            s = [entropy_score(r["p"],float(r["zip_occ_entropy"]))
                 if method=="tolerance_entropy" else float(r[method])
                 for r in (rows[i] for i in ids)]
            top = sorted(range(len(ids)),key=lambda j:(-s[j],ids[j]))[:k]
            hits = sum(labels[j] for j in top)
            dense = sum(labels[j] and rows[ids[j]]["y"]>=100 for j in top)
            print(name, method, k, hits, dense, round(binary_auroc(s,labels),4),
                  round(aurc(s,labels,ids),5))


if __name__ == "__main__":
    main()
