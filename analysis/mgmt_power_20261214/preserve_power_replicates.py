"""Preserve input bytes, exact source, condition records and all replicate arrays in one NPZ."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import zipfile

import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--results",type=Path,required=True)
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    target=args.results/"MGMT_power_followup_all_replicates.npz"
    temporary=target.with_suffix(".temporary")
    metadata={name:os.getxattr(target,name) for name in os.listxattr(target)
              if name.startswith("user.library")} if target.exists() else {}
    index=[]
    with zipfile.ZipFile(temporary,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as archive:
        def put(name,value):
            with archive.open(name+".npy","w",force_zip64=True) as handle:
                np.lib.format.write_array(handle,np.asarray(value),allow_pickle=False)
        raw=args.archive.read_bytes()
        put("original_input_zip_bytes",np.frombuffer(raw,dtype=np.uint8))
        put("original_input_zip_sha256",hashlib.sha256(raw).hexdigest())
        for path in sorted(root.glob("*.py")):
            put("source__"+path.name,path.read_text())
        for path in sorted((root/"original").glob("*")):
            if path.is_file():put("original_source__"+path.name,np.frombuffer(path.read_bytes(),dtype=np.uint8))
        put("README",(root/"README.md").read_text())
        for path in sorted(args.results.glob("*.json")):
            put("record__"+path.name,path.read_text())
        for path in sorted(args.results.glob("*.csv")):
            put("table__"+path.name,path.read_text())
        for folder in ("original_replay","observed_tcga"):
            for path in sorted((args.results/folder).glob("*")):
                if path.suffix in (".csv",".json",".tex"):
                    put("additional__"+folder+"__"+path.name,path.read_text())
        sd_path=args.results/'original_replay/original_sd_diagnostics.npz'
        if sd_path.exists():
            with np.load(sd_path,allow_pickle=False) as sd:
                for name in sd.files:put('original_sd__'+name,sd[name])
        for phase in ("replicates","confirmation","sensitivity_confirmation"):
            for path in sorted((args.results/phase).glob("*.npz")):
                with np.load(path,allow_pickle=False) as old:
                    for name in ("pvalues","mmd2","fold_summaries","job","signature","seconds"):
                        put(phase+"__"+path.stem+"__"+name,old[name])
                    index.append({"phase":phase,"condition":path.stem,"replicates":len(old["pvalues"])})
        put("replicate_index_json",json.dumps(index))
    temporary.replace(target)
    for name,value in metadata.items():os.setxattr(target,name,value)
    with np.load(target,allow_pickle=False) as saved:
        restored=saved["original_input_zip_bytes"].tobytes()
        assert hashlib.sha256(restored).hexdigest()==str(saved["original_input_zip_sha256"])
        assert len(json.loads(str(saved["replicate_index_json"])))==len(index)
    print(json.dumps({"conditions":len(index),"cohorts":sum(r["replicates"] for r in index),
                      "bytes":target.stat().st_size,"sha256":hashlib.sha256(target.read_bytes()).hexdigest()}))


if __name__=="__main__":main()
