"""Build the AutoBench notebook using the same objective cells as gpqa_summary."""

import json
from pathlib import Path
import sys

import nbformat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'docs'))
from current_results_analysis import Report, objective_heading


def main():
    archive = ROOT / 'runs/autobench_wandb'
    inventory = json.loads((archive / 'inventory.json').read_text())
    template = nbformat.read(ROOT / 'docs/gpqa_summary.ipynb', as_version=4)
    cells = []
    md = lambda text: cells.append(nbformat.v4.new_markdown_cell(text))
    code = lambda text: cells.append(nbformat.v4.new_code_cell(text))
    md('# AutoBench results\n\n'
       f'W&B names starting with `auto`, created from **{inventory["since"]}** through '
       f'**{inventory["until"]}** (UTC; seven days). '
       f'All **{len(inventory["run_ids"])} matching runs** were downloaded with full unsampled histories.\n\n'
       'Qwen4-35B-A3B · AutomationBench simple domain · '
       'workers are identified exclusively by `config.environment.multi_gpu.worker.name`. '
       'The complete download is in `runs/autobench_wandb/`; empty runs remain in the inventory.')
    md('Rankings use finite completed objectives, respecting feasibility when constraints are enabled. '
       'Quality percentages and Capped counts come from the same trial as each ranked result. '
       'Capped counts task generations recorded as truncated. Missing telemetry is left blank.\n\n'
       'Each worker has separate model, framework, concurrency, objective, sampler and seed views, '
       'using the GPQA summary’s tables and plots. Concurrency here counts **agents/tasks**; '
       'the optimized **p95 E2E latency is per inference request**, not whole-task completion time. '
       'Accuracy is the fraction of tasks passing every scored assertion; partial credit is the mean '
       'fraction of scored assertions passed.\n\n'
       'W&B run IDs identify studies. Repeated history rows are verified and deduplicated. '
       'Studies require runtime >7 seconds. fANOVA/PED-ANOVA use recorded per-trial distributions '
       'from matching local W&B IDs when available; missing distributions have explicit skip reasons. '
       'The scorer verification at the end uses two reproducibly sampled local studies and five '
       'stratified task outputs (three correct, two wrong).')
    code("from pathlib import Path\nimport os\nimport sys\n\n"
         "os.environ.setdefault('MPLCONFIGDIR', '/tmp/current-results-matplotlib')\n"
         "ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents)\n"
         "            if (p / 'docs/autobench_results_analysis.py').is_file())\n"
         "sys.path.insert(0, str(ROOT / 'docs'))\n\n"
         "import optuna\nfrom autobench_results_analysis import AutoBenchReport, show_scoring_examples\n"
         "optuna.logging.set_verbosity(optuna.logging.WARNING)\n%matplotlib inline")
    code('report = AutoBenchReport(ROOT)')
    md('## Download inventory and worker coverage')
    code('report.show_inventory()')
    groups = set()
    for path in sorted((archive / 'wandb_export').glob('*/run.json')):
        run = json.loads(path.read_text())
        if not path.with_name('history.jsonl').stat().st_size:
            continue
        contract = run['config']
        worker = contract['environment']['multi_gpu']['worker']['name']
        groups.add((f'Worker {worker}', contract['target_model'].rsplit('/', 1)[-1],
                    contract['framework'], contract['concurrency'],
                    contract['directions'][0], contract['metrics'][0]))
    previous = None
    for group in sorted(groups):
        section, model, framework, concurrency, direction, metric = group
        if (section, model) != previous:
            md(f'## {section}\n\n### {model}')
            code(f'report.show_model_summary({section!r}, {model!r})')
            previous = (section, model)
        md(f'#### Framework · {framework}\n\n##### Concurrency · {concurrency}\n\n'
           f'###### {objective_heading(metric)}')
        for label, name in Report.OBJECTIVE_TABLES:
            md(f'**{label}**')
            code(f'report.show_group_table({group!r}, {name!r})')
        for label, method, options in [
            ('Trial behavior and server startup', 'plot_trial_behavior', ''),
            ('Objective distribution', 'plot_objective_distribution', ', show_empty=True'),
            ('Benchmark-window telemetry', 'plot_benchmark_telemetry', ', show_empty=True'),
        ]:
            md(f'**{label}**')
            code(f'report.{method}({group!r}{options})')
        md('**Studies in this objective**')
        code(f'report.show_study_table({group!r})')
        for label, name in [('fANOVA and PED-ANOVA status and skip reasons', 'importance_reasons'),
                            ('fANOVA and PED-ANOVA estimates', 'importance_pairs')]:
            md(f'**{label}**')
            code(f'report.show_importance_table({group!r}, {name!r})')
    md('## Scorer verification · two local runs, five sampled outputs')
    md('The upstream scorer evaluates the **final simulator state**, rather than whether the final text '
       'claims success. Partial credit is passed/scored assertions; free assertions that were already '
       'satisfied initially are excluded unless explicitly forced into scoring. A task is correct only '
       'when partial credit equals 1 and there is no task execution error.\n\n'
       'The pinned upstream source was downloaded and its complete source-tree hash matched the '
       'benchmark identity in the local evidence. The verification script reconstructs each task from '
       'its frozen reference and saved final state, runs `partial_credit` and `task_completed_correctly`, '
       'and checks every assertion and both trial-level aggregates. '
       'Run `tools/audit_autobench_examples.py --source <pinned-source-directory>` to reproduce the audit.\n\n'
       'Source: [pinned AutomationBench rubric](https://github.com/zapier/AutomationBench/blob/'
       '4a8e1061254004d9dac807054eed33fad7d1ff14/automationbench/rubric/__init__.py).')
    code('show_scoring_examples(ROOT)')
    md('## Audit and provenance')
    code('report.show_audit()')
    notebook = nbformat.v4.new_notebook(cells=cells, metadata=template.metadata)
    destination = ROOT / 'docs/autobench_summary.ipynb'
    nbformat.write(notebook, destination)
    print(f'Created {destination} ({len(cells)} cells)')


if __name__ == '__main__':
    main()
