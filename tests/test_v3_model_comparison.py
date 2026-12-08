"""Small synthetic two-model ledger fixtures for the publication comparison."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import shutil

import numpy as np
import pandas as pd

from factorlab.experiment import digest, dump, read
from factorlab.v3.config import seal
from factorlab.v3.metrics import compute_portfolio_metrics
from factorlab.v3.replay import inventory
from scripts import compare_v3_models as comp


def curves(dates, name, challenger):
    n = len(dates)
    idx = np.resize([0., .002, -.003, .001], n)
    movement = np.resize([0., .003, -.001, .002, -.004], n)
    fixed = name in {"Seed_Rev5", "Random_AST", comp.INDEX}
    alpha = 0 if name == comp.INDEX else .1 + len(name)/40 + .1*(challenger and not fixed)
    net = idx + alpha*movement
    nav = pd.DataFrame({"gross_return": net+.0001, "cost": .0001, "net_return": net,
                        "nav": np.cumprod(1+net)}, index=dates)
    benchmark = pd.Series(idx, index=dates)
    metrics = compute_portfolio_metrics(nav, benchmark, benchmark)
    nav.insert(0, "date", dates.strftime("%Y-%m-%d"))
    return nav, metrics


def receipt(folder):
    files = inventory(folder)
    files.pop("artifacts.json", None)
    dump(folder/"artifacts.json", seal(files))
    dump(folder/"verification.json", {"matched": True, "model_calls": 0, "files": inventory(folder),
                                      "journal_attempts_replayed": 1, "rtol": 1e-8, "atol": 1e-10})


def synthetic_matrix(root, challenger, effort="high"):
    """Simulated fixture manifests use unmistakably fictional model names."""
    archives = comp.stages(root)
    for stage, p in archives.items():
        w = "W3" if stage == comp.TRADING else stage
        cfg = read(comp.paper.ROOT/"configs"/comp.paper.CONFIGS[w])
        provider = {"provider": "openai" if challenger else "codex", "model": "fixture_b" if challenger else "fixture_a",
                    "is_llm": True, "reasoning_effort": effort}
        if challenger:
            provider["json_mode"] = True
        manifest = {"config": cfg, "provider": provider, "runtime": {"fixture": "1"},
                    "source_sha256": {"research.py": "test-only"}, "macro_sha256": None}
        dump(p/"manifest.json", seal(manifest))
        dates = {s: pd.date_range(bounds[0],bounds[1],periods=16).normalize() for s,bounds in cfg["periods"].items()}
        audit = {k:cfg[k] for k in ("market_fingerprint","index_close_sha256")}
        audit["periods"] = {s:{"start":str(days[0].date()),"end":str(days[-1].date()),"trading_days":len(days)}
                            for s,days in dates.items()}
        dump(p/"data-audit.json",audit)
        dump(p/"usage.json",{"attempts":1,"input_tokens":31,"output_tokens":20,
                             "transport_errors":0,"parse_errors":0,"validation_errors":0})
        dump(p/"journal/fixture--01.json",{"provider":provider,"usage":{"prompt_tokens":31,"completion_tokens":20},
                                           "transport_error":None,"parse_error":None,"validation_error":None})
        n = 3 + cfg["research"]["generations"]*cfg["research"]["slots"]
        slots = {a:(1 if a=="Seed_Rev5" else n) for a in cfg["arms"]}
        cmd = "trade" if stage==comp.TRADING else ("evaluate" if w=="W3" else "run")
        dump(p/"run.json",seal({"command":cmd,"external_freeze":stage==comp.TRADING,"budget":{"candidate_slots":slots}}))
        names = [*cfg["arms"],comp.POOL,comp.RIDGE]
        scenarios = {f"{mult}x":{"cost_multiplier":mult,"slippage_bps":slip,
                                  "factors":{k:{} for k in names},
                                  "accounts":{k:{} for k in comp.paper.ACCOUNTS} if stage==comp.TRADING else {}}
                     for mult,slip in cfg["stress"]["cost_scenarios"]}
        dump(p/"stress.json",{"scenarios":scenarios})
        if stage == comp.TRADING:
            parent = archives["W3"]
            (p/"source-freeze").mkdir()
            for f in ("manifest.json","frozen_v3.json","archive.json","validation.json"):
                shutil.copyfile(parent/f,p/"source-freeze"/f)
            shutil.copytree(parent/"policies",p/"source-freeze/policies")
            books, quality = {}, {}
            session = {"snapshot":{"signal_date":str(dates["test"][0].date())},
                       "execution_date":str(dates["test"][1].date()),
                       "decision":{"audit":{"n_claims":3,"n_errors":int(challenger)},
                                   "trace":{"risk":{"order_verdicts":[{"action":"VETO"}]}}}}
            for k in comp.paper.ACCOUNTS:
                nav, m = curves(dates["test"],k,challenger)
                books[k] = {"nav":nav.to_dict("records"),"metrics":m,"sessions":[] if k==comp.INDEX else [session]}
                quality[k] = {"claims":3,"incorrect_claims":int(challenger)}
            dump(p/"accounts.json",books)
            dump(p/"trading-quality.json",quality)
            returns = {k:v["metrics"]["period_return"] for k,v in books.items()}
            attr = {key:returns[a]-returns[b] for key,a,b in
                    (("total",comp.TEAM,comp.FIXED),("exposure",comp.MATCHED,comp.FIXED),
                     ("selection_execution",comp.TEAM,comp.MATCHED))}
            attr["exposure_matching"] = {"decision_count":1,"actual":{"max_abs_gap":.04,"at_or_above_threshold":["one"]},
                                         "decisions":[{"signal_date":session["snapshot"]["signal_date"],
                                                       "execution_date":session["execution_date"]}]}
            dump(p/"attribution.json",attr)
            dump(p/"risk-interventions.json",[{"decision_date":session["snapshot"]["signal_date"],
                                                "portfolio_equity_cap":.7,"previous_cap":1.0}])
        else:
            dump(p/"development-input.json","test-development-"+w)
            dump(p/"validation-input.json","test-validation-"+w)
            archive = {k:[{"test_slot":i} for i in range(num)] for k,num in slots.items()}
            dump(p/"archive.json",archive)
            dump(p/"validation.json",{"test_fixture":True})
            gens = cfg["research"]["generations"]
            every = cfg["research"]["meta_interval"]
            schedule = sorted(set(range(every,gens+1,every))|{gens})
            cycles = [{"generation":g,"rollback_event":bool(challenger and g==gens)} for g in schedule]
            policy_name = f"{comp.EVO}-cycles.json"
            dump(p/"policies"/policy_name,cycles)
            frozen = {"manifest_sha256":digest(manifest),"archive_digest":digest(archive),
                      "validation_digest":digest(read(p/"validation.json")),"policies_digest":digest({policy_name:cycles}),
                      "selections":{k:{"fixture":True} for k in names}}
            dump(p/"frozen_v3.json",seal(frozen))
            metrics = {}
            for split,days in dates.items():
                target=p/"factor-nav"/split
                target.mkdir(parents=True)
                metrics[split]={}
                for name in names:
                    nav,m=curves(days,name,challenger)
                    nav.to_csv(target/(name+".csv"),index=False)
                    metrics[split][name]=m
            dump(p/"in-sample.json",{s:metrics[s] for s in ("development","validation")})
            dump(p/"out-of-sample.json",{"test":metrics["test"]})
        receipt(p)


class ModelComparisonTests(TestCase):
    def test_both_complete_matrices_write_check_and_detect_mislabeled_numbers(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            first,second=root/"results",root/"results/fixture-challenger"
            synthetic_matrix(first,False)
            synthetic_matrix(second,True)
            output=root/"comparison.tex"
            argv=["--astra",str(first),"--deepseek",str(second),"--output",str(output)]
            with redirect_stdout(StringIO()):
                comp.main([*argv,"--write"])
                comp.main([*argv,"--check"])
            tex=output.read_text()
            self.assertIn(r"fixture\_b",tex)
            self.assertIn("1/3",tex)
            self.assertIn("沪深 300",tex)
            self.assertIn("95\\% 下限",tex)
            self.assertEqual(tex.count("artifacts sha256"),8)
            output.write_text(tex.replace("1/3","3/1"))
            with redirect_stderr(StringIO()),self.assertRaises(SystemExit):
                comp.main([*argv,"--check"])
            stage=comp.stages(second)["W3"]
            (stage/"journal/fixture--01.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"differs from replay"):
                comp.comparison_tex(first,second)

    def test_reject_lower_effort_and_swapped_trading_freeze(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            first,second=root/"codex",root/"openai"
            synthetic_matrix(first,False)
            synthetic_matrix(second,True,effort="low")
            with self.assertRaisesRegex(ValueError,"high reasoning effort"):
                comp.comparison_tex(first,second)
            book=comp.stages(second)[comp.TRADING]
            frozen=read(book/"source-freeze/frozen_v3.json")["data"]
            frozen["selections"][comp.POOL]={"different_fixture":True}
            dump(book/"source-freeze/frozen_v3.json",seal(frozen))
            receipt(book)
            with self.assertRaisesRegex(ValueError,"different freeze"):
                comp.comparison_tex(first,second)

    def test_reject_source_cost_changes_even_when_stage_receipt_is_valid(self):
        with TemporaryDirectory() as temp:
            root=Path(temp); a,b=root/"a",root/"b"
            doc={"config":{},"source_sha256":{"execution":"old"},"runtime":{},"macro_sha256":None,"provider":{}}
            dump(a/"manifest.json",seal(doc))
            dump(b/"manifest.json",seal({**doc,"source_sha256":{"execution":"new"}}))
            with self.assertRaisesRegex(ValueError,"source SHA"):
                comp.check_design(a,b,"W1")
            dump(b/"manifest.json",seal({**doc,"config":{"portfolio":{"open_cost":0}}}))
            with self.assertRaisesRegex(ValueError,"configuration"):
                comp.check_design(a,b,"W1")

    def test_reject_pairwise_date_reindex_control_drift_and_gross_net_mix(self):
        dates=pd.date_range("2020-01-01",periods=16)
        nav,m=curves(dates,comp.EVO,False)
        calendar={"start":"2020-01-01","end":"2020-01-16","trading_days":16}
        altered=nav.copy()
        altered["date"]=altered.date.astype(object)
        altered.iloc[1,0]="2020-01-01"
        with self.assertRaisesRegex(ValueError,"calendar"):
            comp.aligned_pair([nav,altered],[m,m],calendar,"W3")
        business_days=pd.bdate_range("2020-01-01",periods=16)
        business_nav,business_metrics=curves(business_days,comp.EVO,False)
        shifted=business_nav.copy()
        shifted.iloc[2,0]="2020-01-04"  # Friday changed to Saturday, same endpoints and row count.
        business_cal={**calendar,"end":str(business_days[-1].date())}
        with self.assertRaisesRegex(ValueError,"paired NAV dates differ"):
            comp.aligned_pair([business_nav,shifted],[business_metrics]*2,business_cal,"W3")
        altered,m2=curves(dates,comp.EVO,True)
        with self.assertRaisesRegex(ValueError,"model-independent"):
            comp.aligned_pair([nav,altered],[m,m2],calendar,"fixed",control=True)
        altered=nav.copy()
        altered["net_return"]=altered["gross_return"]
        with self.assertRaisesRegex(ValueError,"fee convention"):
            comp.aligned_pair([nav,altered],[m,m],calendar,"W3")
