"""Raw-data loading for the final Task 1 model (self-contained copy of the parts of datathon_final_v3/src/data.py it needs)."""
from pathlib import Path
import pandas as pd

GENERAL_TABLES = ['calendar', 'district_travel', 'outlets', 'road_conditions', 'service_allowance', 'traffic_speed', 'vehicles']


def hhmm_to_min(s: pd.Series) -> pd.Series:
    """'HH:MM' -> minutes after midnight (float, NaN for blanks)."""
    s = s.astype('string')
    h = pd.to_numeric(s.str.slice(0, 2), errors='coerce')
    m = pd.to_numeric(s.str.slice(3, 5), errors='coerce')
    return (h * 60 + m).astype(float)


def add_payday_window(cal: pd.DataFrame) -> pd.DataFrame:
    """pay12 = 1 on the first and second calendar day after a payday."""
    c = cal.copy()
    assert (pd.to_datetime(c.date).diff().dropna().dt.days == 1).all(), 'calendar.csv must hold one row per consecutive date'
    pay = c.is_payday.astype(int)
    c['pay12'] = ((pay.shift(1, fill_value=0) == 1) | (pay.shift(2, fill_value=0) == 1)).astype(int)
    return c


def load_general(data_dir) -> dict:
    d = Path(data_dir) / 'General Data'
    g = {n: pd.read_csv(d / f'{n}.csv') for n in GENERAL_TABLES}
    g['calendar'] = add_payday_window(g['calendar'])
    return g


def load_task1(data_dir) -> dict:
    d = Path(data_dir)
    return dict(dtr=pd.read_csv(d / 'Training Data' / 'deliveries_train.csv'),
                ltr=pd.read_csv(d / 'Training Data' / 'route_legs_train.csv'),
                dte=pd.read_csv(d / 'Test Data' / 'task1_test_inputs.csv'),
                lte=pd.read_csv(d / 'Test Data' / 'route_legs_test.csv'))
