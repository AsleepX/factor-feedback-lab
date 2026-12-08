"""Run the independent W3 Single_Agent_PM alongside the original trading command.

Use the same Python environment and QLIB_DATA_DIR as the trading process.
Start after its source-freeze exists and before it reaches Single_Agent_PM.
--check-demo uses a completed offline demo to test scheduling equivalence.
"""
import argparse
from contextlib import contextmanager
import fcntl
import getpass
import os
from pathlib import Path
import re

from factorlab.experiment import dump, read
from factorlab.v3.agent_team import _team_decision
from factorlab.v3.config import unseal, verify_freeze
from factorlab.v3.execution_v3 import run_account
from factorlab.v3.factor_pool import combine_scores
from factorlab.v3.journal import Journal
from factorlab.v3.market_v3 import MarketV3
from factorlab.v3.provider import create_provider


@contextmanager
def directory_lock(directory, nonblocking=False):
    fd = os.open(directory, os.O_RDONLY)
    try:
        flags = fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0)
        fcntl.flock(fd, flags)
        yield
    finally:
        os.close(fd)


def pm_records(directory):
    records = sorted(directory.glob('Single_Agent_PM.*.json'))
    if any(not re.fullmatch(r'Single_Agent_PM\.\d{4}-\d{2}-\d{2}\.pm--\d{2,}\.json', p.name)
           for p in records):
        raise ValueError('Unexpected single-manager journal key')
    return records


def publish(staged, canonical):
    # Both folders must be on one filesystem. Create-only links are atomic.
    with directory_lock(canonical):
        for path in staged:
            dest = canonical / path.name
            if dest.exists() and dest.read_bytes() != path.read_bytes():
                raise ValueError(f'Concurrent single-manager results conflict at {path.name}')
        for path in staged:
            dest = canonical / path.name
            if not dest.exists():
                os.link(path, dest)


def run(args):
    study, scratch = args.study.resolve(), args.scratch.resolve()
    if study.is_relative_to(scratch) or scratch.is_relative_to(study):
        raise ValueError('Choose a separate sibling scratch directory')
    canonical = study / 'journal'
    manifest = unseal(study / 'manifest.json')
    freeze_path = study / 'source-freeze'
    frozen = verify_freeze(freeze_path)
    if manifest != unseal(freeze_path / 'manifest.json'):
        raise ValueError('Trading and frozen study manifests differ')
    scratch.mkdir(parents=True, exist_ok=True)
    with directory_lock(freeze_path, nonblocking=True), directory_lock(scratch, nonblocking=True):
        if scratch.stat().st_dev != canonical.stat().st_dev:
            raise ValueError('Use scratch on the same filesystem as the study')
        binding = {'manifest': read(study / 'manifest.json')['sha256'],
                   'freeze': read(freeze_path / 'frozen_v3.json')['sha256']}
        receipt = scratch / 'inputs.json'
        if receipt.exists() and read(receipt) != binding:
            raise ValueError('Scratch was previously bound to different inputs')
        dump(receipt, binding)
        if not args.check_demo and pm_records(canonical):
            saved = scratch / 'account.json'
            if not saved.exists():
                raise ValueError('The canonical single-manager account has already started')
            records = pm_records(scratch / 'journal')
            if {p.name.split('--')[0] for p in records} != {
                    'Single_Agent_PM.' + s['snapshot']['signal_date'] + '.pm' for s in read(saved)['sessions']}:
                raise ValueError('Incomplete saved account')
            for path in pm_records(canonical):
                source = scratch / 'journal' / path.name
                if not source.is_file() or path.read_bytes() != source.read_bytes():
                    raise ValueError('The canonical account has independent records')
            publish(records, canonical)
            print(f'Recovered {len(records)} previously completed attempts.', flush=True)
            return
        if args.check_demo:
            provider = create_provider('demo')
        else:
            os.environ['OPENAI_BASE_URL'] = 'https://api.deepseek.com'
            os.environ['OPENAI_API_KEY'] = getpass.getpass('DeepSeek credential (hidden): ')
            provider = create_provider('openai', 'deepseek-flash', 'high')
            del os.environ['OPENAI_API_KEY']
        if provider.metadata != manifest['provider']:
            raise ValueError('Provider differs from the accepted trading study')

        cfg = manifest['config']
        trading = cfg['trading']
        market = MarketV3(args.data, cfg['market'], allowed_fields=cfg['allowed_fields'], **cfg['portfolio'])
        selection = frozen['selections'][trading['signal_selection']]
        bounds = cfg['periods']['test']
        first = market.calendar.get_indexer([bounds[0]])[0]
        start = market.calendar[max(0, first - 60)].date().isoformat()
        scores = combine_scores(selection, {key: market.compute_scores(frozen['trees'][key], start, bounds[1])
                                            for key in selection['ids']})
        macro = study / 'macro.csv'
        trading_cfg = {**cfg, 'macro_csv_path': macro if macro.is_file() else None}
        journal = Journal(scratch, provider)
        account = run_account(market, scores, trading_cfg,
                              lambda s: _team_decision(journal, s, None, trading, False))
        totals = journal.finish()
        staged = pm_records(journal.directory)
        keys = {p.name.split('--')[0] for p in staged}
        if len(staged) != totals['attempts'] or len(keys) != len(account['sessions']):
            raise ValueError('Single-manager journal coverage differs from the account ledger')
        dump(scratch / 'account.json', account)
        if args.check_demo:
            if account != read(study / 'accounts.json')['Single_Agent_PM']:
                raise ValueError('Independent demo account differs from canonical ledger')
            if [p.name for p in staged] != [p.name for p in pm_records(canonical)]:
                raise ValueError('Demo attempts differ')
            for p in staged:
                left, right = read(p), read(canonical / p.name)
                left.pop('latency_ms')
                right.pop('latency_ms')
                if left != right:
                    raise ValueError(f'Demo journal content differs at {p.name}')
        else:
            publish(staged, canonical)
        print(f"Verified {len(keys)} decisions across {len(staged)} attempts.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', required=True, type=Path)
    parser.add_argument('--scratch', required=True, type=Path)
    parser.add_argument('--data', type=Path, default=os.environ.get('QLIB_DATA_DIR'))
    parser.add_argument('--check-demo', action='store_true')
    run(parser.parse_args())
