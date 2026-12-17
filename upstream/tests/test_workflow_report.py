# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Version-bound workflow delivery must reject stale sources, tests and data."""
import json
import subprocess
from pathlib import Path
import sys
import tempfile
import unittest

from nanolize.capabilities import plan_capabilities
from nanolize.capability_verification import capture_capability_baseline, verify_capability_scope
from nanolize.workflow import create_run_report


class WorkflowReportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='nanolize-workflow-report-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root/'core.py').write_text('def value():\n    return 7\n')
        (self.root/'optional.py').write_text('# optional\n'*70+'def extra():\n    return 9\n')
        (self.root/'tests').mkdir()
        (self.root/'tests/check.py').write_text('import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).parents[1]))\nfrom core import value\nassert value()==7\n')
        (self.root/'fixture.bin').write_bytes(b'original explicit data')
        self.artifacts = self.root/'.nanolize'
        self.artifacts.mkdir()
        self.manifest = {
            'schema_version':1,'name':'Reusable sample','goal':'Preserve the core behavior',
            'capabilities':[{'id':'core','label':'Core','required':True,'paths':['core.py']},
                            {'id':'optional','label':'Optional','paths':['optional.py']}],
            'checks':[{'name':'behavior','argv':[sys.executable,'-B','tests/check.py'],
                       'capabilities':['core'],'inputs':['tests/check.py','fixture.bin'],'compare':'output'}],
        }

    def capture_and_verify(self):
        plan = plan_capabilities(self.root,self.manifest,50)
        capture = capture_capability_baseline(self.root,plan,allow_execution=True)
        (self.root/'optional.py').unlink()
        result = verify_capability_scope(self.root,capture['baseline_path'],allow_execution=True)
        self.assertEqual(result['status'],'checks_passed',result.get('issues'))
        path=self.artifacts/'verified.json';path.write_text(json.dumps(result))
        return result,path

    def test_report_binds_current_source_and_renders_actual_and_estimated(self):
        result,path=self.capture_and_verify()
        report=create_run_report(self.root,path,output=self.artifacts/'run.json',html_output=self.artifacts/'result.html')
        # A rewrite is delivered only after a passing candidate-bound installation.
        self.assertEqual(report['status'],'unverified')
        self.assertEqual(report['verification']['checks'],result['checks'])
        self.assertEqual(report['actual_size']['source_lines'],result['actual_size']['source_lines'])
        self.assertIsNone(report['estimated_size'])
        self.assertEqual(report['delivery']['installation_status'],'not_run')
        self.assertTrue(Path(report['html_path']).is_file())

    def test_a_report_is_made_of_a_comparison_beyond_the_bound_of_other_records(self):
        # A job saves a comparison within the bound a comparison has (256 MiB) and reads it with that; a
        # report made by hand of the record the job delivered from read it with the 32 MiB of every record,
        # and said "verification.json exceeds its size bound".
        from nanolize import records
        result,path=self.capture_and_verify()
        path.write_text(json.dumps({**result,'padding':'x'*records.MAX_RECORD_BYTES}))
        with self.assertRaises(records.RecordTooLarge):
            records.read_json(path)
        report=create_run_report(self.root,path)
        self.assertEqual(report['verification']['checks'],result['checks'])
        self.assertEqual(report['obligation_ledger'],result['obligation_ledger'])

    def test_source_and_test_edits_after_verification_are_rejected(self):
        _,path=self.capture_and_verify()
        for filename in ['core.py','tests/check.py']:
            p=self.root/filename;old=p.read_bytes();p.write_bytes(old+b'\n# later edit\n')
            with self.assertRaisesRegex(ValueError,'binding|changed code'):
                create_run_report(self.root,path)
            p.write_bytes(old)

    def test_explicit_non_source_data_edits_after_verification_are_rejected(self):
        _,path=self.capture_and_verify()
        (self.root/'fixture.bin').write_bytes(b'changed later')
        with self.assertRaisesRegex(ValueError,'inputs changed'):
            create_run_report(self.root,path)

    def test_old_records_without_candidate_binding_are_not_silently_attached(self):
        result,path=self.capture_and_verify();result.pop('candidate_source_sha256')
        path.write_text(json.dumps(result))
        with self.assertRaisesRegex(ValueError,'binding'):
            create_run_report(self.root,path)

    def test_saved_ledger_badges_are_recomputed_from_bound_observations(self):
        result,path=self.capture_and_verify()
        expected=result['obligation_ledger']
        result['obligation_ledger']={'summary':{'complete':True},'records':[{'capability':'invented','status':'verified'}]}
        path.write_text(json.dumps(result))
        report=create_run_report(self.root,path)
        self.assertEqual(report['obligation_ledger'],expected)

    def test_installation_must_match_candidate_and_cannot_hide_a_regression(self):
        result,path=self.capture_and_verify()
        installation={'operation':'installation_check','status':'failed',
            **{k:result[k] for k in ['repository_id','candidate_source_sha256','candidate_contract_sha256']}}
        install_path=self.artifacts/'install.json';install_path.write_text(json.dumps(installation))
        report=create_run_report(self.root,path,installation_path=install_path)
        self.assertEqual(report['status'],'unverified')
        result['status']='regressed';path.write_text(json.dumps(result))
        report=create_run_report(self.root,path,installation_path=install_path)
        self.assertEqual(report['status'],'regressed')
        installation['candidate_source_sha256']='wrong';install_path.write_text(json.dumps(installation))
        with self.assertRaisesRegex(ValueError,'different candidate'):
            create_run_report(self.root,path,installation_path=install_path)

    def test_report_cannot_relabel_evidence_as_a_different_git_revision(self):
        subprocess.run(['git','init','-q',str(self.root)],check=True)
        subprocess.run(['git','-C',str(self.root),'add','.'],check=True)
        commit=['git','-C',str(self.root),'-c','user.name=Test','-c',
                'user.email=test@example.invalid','commit','-qm','baseline']
        subprocess.run(commit,check=True)
        plan=plan_capabilities(self.root,self.manifest,50)
        capture=capture_capability_baseline(self.root,plan,allow_execution=True)
        (self.root/'optional.py').unlink()
        subprocess.run(['git','-C',str(self.root),'add','-u'],check=True)
        subprocess.run(commit,check=True)
        result=verify_capability_scope(self.root,capture['baseline_path'],allow_execution=True)
        self.assertEqual(result['status'],'checks_passed',result.get('issues'))
        path=self.artifacts/'verified.json';path.write_text(json.dumps(result))
        installation={'operation':'installation_check','status':'passed','git_head':'0'*40,
            **{k:result[k] for k in ['repository_id','candidate_source_sha256','candidate_contract_sha256']}}
        install_path=self.artifacts/'install.json';install_path.write_text(json.dumps(installation))
        with self.assertRaisesRegex(ValueError,'Installation.*Git revision'):
            create_run_report(self.root,path,installation_path=install_path)
        subprocess.run(commit+['--allow-empty'],check=True)
        with self.assertRaisesRegex(ValueError,'Verification.*Git revision'):
            create_run_report(self.root,path)


if __name__ == '__main__':
    unittest.main()
