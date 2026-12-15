"""Recover exact cache-recorded source into an isolated snapshot for TCGA.

No network, source-check bypass, cache rebuild, or edits to training checkouts.
Reads Git history available locally. Exact recorded source SHA256 is required.
Run unchanged with the existing alternative-models-training-env Python.
"""
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tarfile
import tempfile

def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def sha_file(p):return sha_bytes(Path(p).read_bytes())
def git(repo,*args):
    r=subprocess.run(['git','-C',str(repo),*args],capture_output=True)
    if r.returncode:raise ValueError('Local Git operation failed: '+r.stderr.decode(errors='replace')[:800])
    return r.stdout

def safe_path(root,name):
    q=PurePosixPath(name)
    if not q.parts or q.is_absolute() or '..' in q.parts or '.git' in q.parts:
        raise ValueError('Unsafe recorded source path: '+name)
    p=root.joinpath(*q.parts)
    if not p.resolve().is_relative_to(root.resolve()):raise ValueError('Source path escapes snapshot')
    return p

def mismatches(root,expected):
    return [name for name,digest in expected.items() if not safe_path(root,name).is_file() or sha_file(safe_path(root,name))!=digest]

def recover(repo,cache_path,parent):
    raw=Path(cache_path).read_bytes(); meta=json.loads(raw); expected=meta.get('source_sha256')
    if not isinstance(expected,dict) or not expected:raise ValueError('Cache has no recorded source SHA256 map')
    for name,value in expected.items():
        safe_path(parent,name)
        if not isinstance(value,str) or not re.fullmatch('[a-f0-9]{64}',value):raise ValueError('Invalid recorded source checksum')
    cache_signature=sha_bytes(raw); target=parent/('tcga-cache-source-'+cache_signature[:16])
    if target.exists():
        receipt=json.loads((target/'TCGA_SOURCE_RECOVERY.json').read_text())
        if receipt['cache_metadata_sha256']!=cache_signature or mismatches(target,expected):
            raise ValueError('Existing recovered snapshot differs; preserved for inspection: '+str(target))
        return target,receipt
    commit=meta.get('git_commit','')
    if not isinstance(commit,str) or not re.fullmatch('[a-f0-9]{7,40}',commit):
        raise ValueError('Cache lacks a valid recorded Git commit; refusing to guess its base tree')
    commit=git(repo,'rev-parse','--verify',commit+'^{commit}').decode().strip()
    parent.mkdir(parents=True,exist_ok=True)
    temp=Path(tempfile.mkdtemp(prefix='.tcga-source-recovery-',dir=parent))
    try:
        archive=git(repo,'archive','--format=tar',commit)
        with tarfile.open(fileobj=io.BytesIO(archive),mode='r:') as t:
            if sum(m.size for m in t.getmembers())>256*1024*1024:raise ValueError('Unexpectedly large source archive')
            for member in t.getmembers():
                name=member.name.rstrip('/')
                if not name:continue
                p=safe_path(temp,name)
                if member.isdir():p.mkdir(parents=True,exist_ok=True)
                elif member.isfile():
                    p.parent.mkdir(parents=True,exist_ok=True)
                    with t.extractfile(member) as f:p.write_bytes(f.read())
                    p.chmod(member.mode&0o777)
                else:raise ValueError('Git archive contains a link or unsupported entry: '+name)
        origins={}; unresolved=[]
        for name in mismatches(temp,expected):
            # A saved cache can record an uncommitted change later committed on
            # another local branch. Recover that exact blob, never a near match.
            commits=[commit,git(repo,'rev-parse','HEAD').decode().strip()]
            commits+=git(repo,'log','--all','--format=%H','--',name).decode().splitlines()
            found=None; seen=set()
            # A cache can record a still-present uncommitted historical edit.
            # Use it only when its bytes match the recorded SHA256 exactly.
            live=safe_path(repo,name)
            if live.is_file():
                raw=live.read_bytes()
                if sha_bytes(raw)==expected[name]:found=('live-exact-sha256:'+expected[name],raw)
            for candidate in commits:
                if found is not None:break
                if candidate in seen:continue
                seen.add(candidate)
                r=subprocess.run(['git','-C',str(repo),'show',candidate+':'+name],capture_output=True)
                if r.returncode==0 and sha_bytes(r.stdout)==expected[name]:found=(candidate,r.stdout);break
            if found is None:unresolved.append(name);continue
            p=safe_path(temp,name);p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(found[1]);origins[name]=found[0]
        if unresolved:
            diagnostic=dict(status='EXACT_SOURCE_UNAVAILABLE_IN_LOCAL_GIT',cache_metadata_sha256=cache_signature,recorded_commit=commit,unresolved_files=[dict(path=n,expected_sha256=expected[n],live_sha256=sha_file(safe_path(repo,n)) if safe_path(repo,n).is_file() else None) for n in unresolved],source_checks_bypassed=False)
            report=parent/('tcga-source-unresolved-'+cache_signature[:16]+'.json')
            report.write_text(json.dumps(diagnostic,indent=2)+'\n')
            raise ValueError('Exact source not found locally for '+', '.join(unresolved)+'. Diagnostic: '+str(report))
        if mismatches(temp,expected):raise ValueError('Recovered source failed final SHA256 verification')
        for n in ('manifests/patient_labels.csv','manifests/patient_folds.csv'):
            if not safe_path(temp,n).is_file():raise ValueError('Recorded base lacks '+n)
            if safe_path(repo,n).is_file() and sha_file(safe_path(repo,n))!=sha_file(safe_path(temp,n)):
                raise ValueError('Live and cache-era patient manifests differ: '+n+'; provenance review required')
        receipt=dict(status='ALL_RECORDED_SOURCE_HASHES_MATCH',cache_metadata_sha256=cache_signature,base_commit=commit,files_verified=len(expected),exact_history_replacements=origins,training_checkout_modified=False,source_checks_bypassed=False)
        (temp/'TCGA_SOURCE_RECOVERY.json').write_text(json.dumps(receipt,indent=2)+'\n')
        os.rename(temp,target)
        return target,receipt
    finally:
        if temp.exists():shutil.rmtree(temp)

