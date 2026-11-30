"""Publication invariants and allowlisted source capture, no GPU or credentials."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import shutil
from alternative_models.jobs import publish_from_runai as publisher
from alternative_models.jobs.capture_live_scripts import capture

ROOT=Path(__file__).resolve().parents[2]
JOBS=ROOT/'alternative_models/jobs'

class Publication(unittest.TestCase):
 def test_archived_sources_match_manifest(self):
  for item in json.loads((JOBS/'source_manifest.json').read_text())['files']:
   self.assertEqual(hashlib.sha256((ROOT/item['path']).read_bytes()).hexdigest(),item['sha256'])
 def test_capture_excludes_secrets_data_symlinks_and_preserves_bytes(self):
  with tempfile.TemporaryDirectory() as d:
   base=Path(d)/'base';base.mkdir();out=Path(d)/'capture'
   payload=b'#!/bin/bash\nprintf "hello"\r\n'
   (base/'run_patch_inprocess.sh').write_bytes(payload)
   (base/'run_wsi_roi.py').write_text('API_KEY="never-upload-this-secret"\n')
   (base/'rclone.conf').write_text('token=private')
   (base/'checkpoint.pt').write_bytes(b'model')
   (base/'switch_patch_to_full_gpu.py').symlink_to(base/'checkpoint.pt')
   result=capture(base,out)
   self.assertEqual(result['files'],1)
   self.assertEqual(result['rejected'],2)
   self.assertEqual((out/'base/run_patch_inprocess.sh').read_bytes(),payload)
   combined=''.join(p.read_text() for p in out.rglob('*') if p.is_file())
   self.assertNotIn('never-upload-this-secret',combined)
   self.assertFalse((out/'base/rclone.conf').exists())
   with self.assertRaises(ValueError):capture(base,out)
 def test_future_launcher_help_cannot_submit_and_rejects_bad_backbone(self):
  script=JOBS/'patch/run_job.sh'
  self.assertEqual(subprocess.run(['bash',str(script),'--help'],capture_output=True).returncode,0)
  self.assertNotEqual(subprocess.run(['bash',str(script),'submit','invalid'],capture_output=True).returncode,0)
  text=script.read_text()
  self.assertIn('--workers 0',text)
  self.assertIn('-catalog-v1',text)
  self.assertNotIn('standard suspend',text)


 def test_publisher_pushes_and_verifies_both_refs_without_job_commands(self):
  with tempfile.TemporaryDirectory() as d:
   base=Path(d);seed=base/'gbm-mgmt-wsi-alternative-models';seed.mkdir()
   def git(*args):return subprocess.check_output(['git',*map(str,args)],cwd=seed,stderr=subprocess.DEVNULL,text=True).strip()
   git('init','-b','seed');git('config','user.name','Test');git('config','user.email','test@example.invalid')
   (seed/'README.md').write_text('base\n');git('add','.');git('commit','-m','base');ancestor=git('rev-parse','HEAD')
   target=seed/'alternative_models/jobs';target.mkdir(parents=True)
   shutil.copyfile(JOBS/'capture_live_scripts.py',target/'capture_live_scripts.py')
   (target/'source_manifest.json').write_text('{"files": []}\n')
   git('add','.');git('commit','-m','catalog')
   git('branch',publisher.CATALOG);git('branch',publisher.RESUME)
   bundle=base/'publication.bundle';git('bundle','create',bundle,publisher.CATALOG,publisher.RESUME,'^'+ancestor)
   remote=base/'remote.git';git('init','--bare',remote)
   tools=base/'bin';tools.mkdir();gh=tools/'gh';gh.write_text('#!/bin/sh\nexit 0\n');gh.chmod(0o755)
   with patch.object(publisher,'REMOTE',str(remote)):
    publisher.publish(base,bundle)
    publisher.publish(base,bundle)
   receipt=json.loads((base/'experiments/alternative-models/publication/training-job-push-receipt.json').read_text())
   self.assertEqual(set(receipt['branches']),{'refs/heads/'+publisher.CATALOG,'refs/heads/'+publisher.RESUME})
   self.assertFalse(receipt['jobs_modified'])
   self.assertEqual(git('branch','--show-current'),'seed')

if __name__=='__main__':unittest.main()
