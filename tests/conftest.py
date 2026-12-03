import pandas as pd
import pytest

from roboin import db, features, riskmodel, simulate


@pytest.fixture(scope="session")
def sim_env(tmp_path_factory):
    p = tmp_path_factory.mktemp("sim") / "s.db"
    con = simulate.write_db(p, seed=5, start="2013-01-01", end="2024-12-31")
    nav, sch = db.load_nav(con), db.load_schemes(con)
    panel = riskmodel.add_risk_targets(features.build_panel(nav, sch), nav)
    return {"path": p, "con": con, "nav": nav, "sch": sch, "panel": panel}
