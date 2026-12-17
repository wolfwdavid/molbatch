"""Download a small molecule set from the public ChEMBL web services.

Approved (max_phase=4) small molecules, ChEMBL id + canonical SMILES only.
ChEMBL is released under CC BY-SA 3.0; see data/SOURCE.json and the README.
"""
import csv
import json
import pathlib
import urllib.request

API = "https://www.ebi.ac.uk/chembl/api/data"
QUERY = ("/molecule.json?max_phase=4&molecule_type=Small%20molecule"
         "&only=molecule_chembl_id,molecule_structures&limit=1000&offset={offset}")
WANT = 2400
OUT = pathlib.Path(__file__).resolve().parent.parent / "data"


def get(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return json.load(r)


def main():
    status = get(API + "/status.json")
    rows, offset = [], 0
    while len(rows) < WANT:
        page = get(API + QUERY.format(offset=offset))["molecules"]
        if not page:
            break
        for m in page:
            smiles = (m.get("molecule_structures") or {}).get("canonical_smiles")
            if smiles:
                rows.append((m["molecule_chembl_id"], smiles))
        offset += 1000
    rows = rows[:WANT]
    with open(OUT / "molecules.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["chembl_id", "smiles"])
        w.writerows(rows)
    (OUT / "SOURCE.json").write_text(json.dumps({
        "source": "ChEMBL web services, " + API + QUERY.format(offset="N"),
        "chembl_db_version": status["chembl_db_version"],
        "chembl_release_date": status["chembl_release_date"],
        "licence": "CC BY-SA 3.0 Unported",
        "licence_url": "https://creativecommons.org/licenses/by-sa/3.0/",
        "molecules": len(rows),
    }, indent=2) + "\n")
    print(f"wrote {len(rows)} molecules from {status['chembl_db_version']}")


if __name__ == "__main__":
    main()
