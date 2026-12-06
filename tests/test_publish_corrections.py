"""Moved Hub documentation must retain working repository evidence links."""

import importlib.util
from pathlib import Path

import pytest


def test_hub_report_resolves_relative_links_and_preserves_external_links():
    spec = importlib.util.spec_from_file_location('publish_corrections', Path('scripts/publish_corrections.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = '[source](../docs/literature.md#method) [evidence](claim-ledger.json) [paper](https://arxiv.org/abs/2107.03374) [local](#findings)'
    result = module.portable_report(source)
    base = 'https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/blob/main/'
    assert f'[source]({base}docs/literature.md#method)' in result
    assert f'[evidence]({base}reports/claim-ledger.json)' in result
    assert '[paper](https://arxiv.org/abs/2107.03374)' in result
    assert '[local](#findings)' in result


def test_only_exact_new_pdf_storage_rule_is_allowed():
    spec = importlib.util.spec_from_file_location('publish_corrections', Path('scripts/publish_corrections.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    before = '*.safetensors filter=lfs diff=lfs merge=lfs -text\n'
    rule = 'corrections/2026-11-12/paper.pdf filter=lfs diff=lfs merge=lfs -text\n'
    assert module.check_storage_rule(before, before + rule) == rule.strip()
    with pytest.raises(ValueError, match='storage rules'):
        module.check_storage_rule(before, rule)
    with pytest.raises(ValueError, match='storage rules'):
        module.check_storage_rule(before, before + rule + '*.pt text\n')


def test_each_correction_chains_from_the_previous_receipt():
    spec = importlib.util.spec_from_file_location('publish_corrections', Path('scripts/publish_corrections.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.plan_for('2026-11-12')['prior'] is None
    assert module.plan_for('2026-11-26')['evidence'] == ('registered-rule-evidence-2026-11-26.json',)
    latest = module.plan_for('2026-12-05')
    assert latest['prior'] == 'reports/reviews/publication-2026-11-26.json' and Path(latest['prior']).is_file()
    assert all(name.endswith('-2026-12-05.json') for name in latest['evidence'])
    revision = module.plan_for('2026-12-06')
    assert revision['prior'] == 'reports/reviews/publication-2026-12-05.json' and Path(revision['prior']).is_file()
    assert revision['evidence'] == ('bootstrap-agreement-2026-12-06.json',)
    audit_rev = module.plan_for('2026-12-06-audit')
    assert audit_rev['prior'] == 'reports/reviews/publication-2026-12-06.json' and Path(audit_rev['prior']).is_file()
    assert audit_rev['evidence'] == ('independent-audit-2026-12-06.json',)
    with pytest.raises(ValueError, match='No correction plan'):
        module.plan_for('1999-01-01')
