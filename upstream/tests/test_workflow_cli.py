# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the documented reusable workflow through the installed CLI adapter."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class WorkflowCliTests(unittest.TestCase):
    def run_cli(self,*args):
        result=subprocess.run([sys.executable,'-m','nanolize',*map(str,args),'--json'],capture_output=True,text=True,timeout=40)
        return result,json.loads(result.stdout)

    def test_full_source_scope_to_version_bound_result_and_stale_rejection(self):
        with tempfile.TemporaryDirectory(prefix='nanolize-workflow-cli-') as directory:
            root=Path(directory);art=root/'.nanolize';art.mkdir()
            (root/'core.py').write_text('def value():\n    return 7\n')
            (root/'optional.py').write_text('# optional\n'*70+'def extra():\n    return 8\n')
            (root/'tests').mkdir()
            (root/'tests/check.py').write_text('import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).parents[1]))\nfrom core import value\nassert value()==7\n')
            manifest={'schema_version':1,'name':'CLI sample','goal':'Keep core processing',
                'capabilities':[{'id':'core','label':'Core','required':True,'paths':['core.py'],
                    'features':[{'label':'Value retrieval','description':'Return a stable result.'}]},
                    {'id':'optional','label':'Optional','paths':['optional.py']}],
                'checks':[{'name':'core','argv':[sys.executable,'-B','tests/check.py'],'capabilities':['core'],'compare':'output','inputs':['tests/check.py']}]}
            manifest_path=art/'capabilities.json';manifest_path.write_text(json.dumps(manifest))
            process,plan=self.run_cli('plan',root,'--capabilities',manifest_path,'--retain','50','--exclude','optional','--output',art/'plan.json')
            self.assertEqual(process.returncode,0,process.stderr)
            process,audit=self.run_cli('scope-audit',root,'--plan',art/'plan.json')
            self.assertEqual(process.returncode,0,audit);self.assertEqual(audit['issues'],[])
            process,baseline=self.run_cli('scope-baseline',root,'--plan',art/'plan.json','--allow-execution')
            self.assertEqual(process.returncode,0,baseline.get('issues'))
            (root/'optional.py').unlink()
            process,verified=self.run_cli('scope-verify',root,'--baseline',baseline['baseline_path'],
                '--output',art/'verified.json','--allow-execution')
            self.assertEqual(process.returncode,0,verified.get('issues'))
            self.assertEqual(json.loads((art/'verified.json').read_text())['status'],'checks_passed')
            process,report=self.run_cli('report',root,'--verification',art/'verified.json',
                '--output',art/'run.json','--html',art/'result.html')
            self.assertEqual(process.returncode,1,report)
            self.assertEqual(report['status'],'unverified')
            self.assertEqual(report['delivery']['installation_status'],'not_run')
            self.assertTrue((art/'result.html').is_file())
            (root/'core.py').write_text('def value():\n    return 9\n')
            process,error=self.run_cli('report',root,'--verification',art/'verified.json')
            self.assertEqual(process.returncode,2);self.assertEqual(error['error'],'ValueError')

    def test_installation_cli_never_runs_without_explicit_permission(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);recipe=root/'install.json'
            recipe.write_text(json.dumps([{'name':'smoke','argv':['{python}','-c','raise SystemExit(0)']}]))
            process,error=self.run_cli('install-check',root,'--checks',recipe)
            self.assertEqual(process.returncode,2);self.assertEqual(error['error'],'PermissionError')


if __name__=='__main__':unittest.main()
