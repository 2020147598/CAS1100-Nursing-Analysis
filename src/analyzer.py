import pandas as pd
from scipy import stats
import statsmodels.api as sm

def run_hypothesis_tests(df: pd.DataFrame) -> dict:
    """제안서의 3가지 가설을 통계적으로 검증하고 특이 사례(잔차 상위/하위 병원)를 반환한다."""
    results = {}

    # [가설 1] 피어슨 상관분석: 간호 소통 vs 종합 평가, 의사 소통 vs 종합 평가
    r_nurse, p_nurse = stats.pearsonr(df["H_COMP_1_A_P"], df["H_HSP_RATING_9_10"])
    r_doc, p_doc = stats.pearsonr(df["H_COMP_2_A_P"], df["H_HSP_RATING_9_10"])
    results["h1"] = {
        "r_nurse": r_nurse, "p_nurse": p_nurse,
        "r_doc": r_doc, "p_doc": p_doc,
    }

    # [가설 2] 다중 선형 회귀분석(OLS): 종합 평가(9-10점) ~ 간호 소통 + 의사 소통
    X = sm.add_constant(df[["H_COMP_1_A_P", "H_COMP_2_A_P"]])
    y = df["H_HSP_RATING_9_10"]
    ols_model = sm.OLS(y, X).fit()
    results["ols_model"] = ols_model

    # [가설 3] 간호 소통 상위 25%(Q3 이상) vs 하위 25%(Q1 이하) 병원 추천율 비교
    q25 = df["H_COMP_1_A_P"].quantile(0.25)
    q75 = df["H_COMP_1_A_P"].quantile(0.75)
    low_group = df[df["H_COMP_1_A_P"] <= q25]["H_RECMND_DY"]
    high_group = df[df["H_COMP_1_A_P"] >= q75]["H_RECMND_DY"]
    t_stat, t_pval = stats.ttest_ind(high_group, low_group, equal_var=False)

    results["h3"] = {
        "q25": q25, "q75": q75,
        "low_mean": low_group.mean(), "low_std": low_group.std(), "low_n": len(low_group),
        "high_mean": high_group.mean(), "high_std": high_group.std(), "high_n": len(high_group),
        "t_stat": t_stat, "t_pval": t_pval,
    }

    # [사례 추출] 회귀 예측치 대비 실제 평가가 크게 벗어난 예외 사례 (보고서 고찰용)
    df_case = df.copy()
    df_case["predicted_rating"] = ols_model.predict(X)
    df_case["residual"] = df_case["H_HSP_RATING_9_10"] - df_case["predicted_rating"]

    results["high_outlier"] = df_case.sort_values(by="residual", ascending=False).head(3)
    results["low_outlier"] = df_case.sort_values(by="residual", ascending=True).head(3)

    return results