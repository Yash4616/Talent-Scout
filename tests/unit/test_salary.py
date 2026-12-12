from talent_scout.analysis.salary import infer_period, observe, parse_salary_text, summarise
from talent_scout.schemas.analysis import PostingExtraction
from talent_scout.schemas.common import PayPeriod
from talent_scout.schemas.posting import Posting


def _posting(pid="1", lo=None, hi=None, predicted=None):
    return Posting(
        id=pid, title="Data Analyst", salary_min=lo, salary_max=hi, salary_is_predicted=predicted
    )


def _ex(pid="1", text=None, period=PayPeriod.UNKNOWN):
    return PostingExtraction(posting_id=pid, salary_text=text, salary_period=period)


class TestParseSalaryText:
    def test_lpa_range_shares_suffix(self):
        p = parse_salary_text("₹8-12 LPA")
        assert (p.low, p.high, p.period) == (800_000, 1_200_000, PayPeriod.YEAR)

    def test_hourly(self):
        p = parse_salary_text("$45 - $55 per hour")
        assert (p.low, p.high, p.period) == (45, 55, PayPeriod.HOUR)

    def test_k_suffix(self):
        p = parse_salary_text("$120k-$150k")
        assert (p.low, p.high) == (120_000, 150_000)

    def test_comma_groups_including_indian(self):
        assert parse_salary_text("£30,000 - £35,000").low == 30_000
        assert parse_salary_text("INR 6,50,000 per annum").low == 650_000

    def test_no_number(self):
        assert parse_salary_text("competitive salary") is None

    def test_pm_timezone_is_not_monthly(self):
        assert parse_salary_text("$4000 shift 9 pm IST").period is PayPeriod.UNKNOWN


class TestInferPeriod:
    def test_bands_usd(self):
        assert infer_period(85_000, "USD") is PayPeriod.YEAR
        assert infer_period(5_000, "USD") is PayPeriod.MONTH
        assert infer_period(40, "USD") is PayPeriod.HOUR
        assert infer_period(1, "USD") is PayPeriod.UNKNOWN

    def test_bands_inr(self):
        assert infer_period(600_000, "INR") is PayPeriod.YEAR
        assert infer_period(50_000, "INR") is PayPeriod.MONTH


class TestObserve:
    def test_predicted_salary_is_excluded(self):
        out = observe(_posting(lo=50_000, hi=60_000, predicted=True), None, "USD")
        assert out.observation is None and out.predicted_excluded

    def test_predicted_falls_back_to_text(self):
        out = observe(_posting(lo=1, hi=2, predicted=True), _ex(text="$90,000 a year"), "USD")
        assert out.observation.midpoint == 90_000 and out.observation.source == "text"

    def test_structured_annual(self):
        out = observe(_posting(lo=80_000, hi=100_000, predicted=False), None, "USD")
        assert out.observation.midpoint == 90_000 and not out.observation.converted

    def test_hourly_converted(self):
        out = observe(_posting(), _ex(text="$40/hr"), "USD")
        assert out.observation.midpoint == 40 * 2080 and out.observation.converted

    def test_garbage_rejected(self):
        out = observe(_posting(), _ex(text="0.5"), "USD")
        assert out.observation is None and out.unparseable

    def test_no_salary(self):
        out = observe(_posting(), None, "USD")
        assert out.observation is None and not out.unparseable


class TestSummarise:
    def test_empty(self):
        s = summarise([], 0, "USD")
        assert s.median is None and s.disclosure_share is None

    def test_single_value(self):
        s = summarise([observe(_posting(lo=70_000, hi=70_000), None, "USD")], 5, "USD")
        assert s.median == s.p25 == s.p75 == 70_000
        assert s.disclosure_share == 0.2

    def test_outlier_removed(self):
        vals = [60_000, 62_000, 65_000, 66_000, 68_000, 70_000, 71_000, 72_000, 400_000]
        outs = [observe(_posting(str(i), v, v), None, "USD") for i, v in enumerate(vals)]
        s = summarise(outs, len(vals), "USD")
        assert s.outliers_removed == 1 and s.median == 67_000

    def test_implausible_value_rejected_before_stats(self):
        out = observe(_posting(lo=2_000_000, hi=2_000_000), None, "USD")  # > USD 1.5M ceiling
        assert out.observation is None and out.unparseable

    def test_fx_applied(self):
        s = summarise(
            [observe(_posting(lo=1_000_000, hi=1_000_000), None, "INR")], 1, "USD", fx_rate=0.012
        )
        assert round(s.median) == 12_000 and s.currency == "USD"
