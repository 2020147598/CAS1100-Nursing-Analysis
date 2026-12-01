import sys
from src.preprocess import load_and_preprocess
from src.analyzer import run_hypothesis_tests
from src.visualizer import create_visualizations

def main():
    raw_path = "data/HCAHPS-Hospital.csv"
    clean_path = "data/cleaned_hcahps.csv"
    output_dir = "output"

    try:
        # 1. 전처리 실행
        df = load_and_preprocess(raw_path, clean_path)

        # 2. 통계 분석 및 가설 검증
        res = run_hypothesis_tests(df)

        print("\n================ [가설 1: 상관관계 분석 결과] ================")
        print(f"- 간호 소통 vs 종합 평가 상관계수 r = {res['h1']['r_nurse']:.4f} (p = {res['h1']['p_nurse']:.2e})")
        print(f"- 의사 소통 vs 종합 평가 상관계수 r = {res['h1']['r_doc']:.4f} (p = {res['h1']['p_doc']:.2e})")

        print("\n================ [가설 2: 다중 선형 회귀분석(OLS)] ================")
        ols = res["ols_model"]
        print(f"- 결정계수 R-squared: {ols.rsquared:.4f}")
        print(f"- 간호 소통 회귀계수(beta_1): {ols.params['H_COMP_1_A_P']:.4f} (p = {ols.pvalues['H_COMP_1_A_P']:.2e})")
        print(f"- 의사 소통 회귀계수(beta_2): {ols.params['H_COMP_2_A_P']:.4f} (p = {ols.pvalues['H_COMP_2_A_P']:.2e})")
        ratio = ols.params["H_COMP_1_A_P"] / ols.params["H_COMP_2_A_P"]
        print(f"-> 간호 소통의 영향력이 의사 소통보다 약 {ratio:.2f}배 더 큼")

        print("\n================ [가설 3: 간호 소통 상/하위 25% 추천율 비교] ================")
        h3 = res["h3"]
        print(f"- 상위 25% 그룹 (n={h3['high_n']}): 평균 추천율 {h3['high_mean']:.2f}% (SD={h3['high_std']:.2f})")
        print(f"- 하위 25% 그룹 (n={h3['low_n']}): 평균 추천율 {h3['low_mean']:.2f}% (SD={h3['low_std']:.2f})")
        print(f"- 격차: +{h3['high_mean'] - h3['low_mean']:.2f}%p (Welch's t = {h3['t_stat']:.2f}, p = {h3['t_pval']:.2e})")

        print("\n================ [특이 사례(Outlier) 병원 샘플] ================")
        cols = ["Facility Name", "State", "H_COMP_1_A_P", "H_COMP_2_A_P", "H_HSP_RATING_9_10", "residual"]
        print("* 간호 소통이 높음에도 종합 평가가 낮았던 병원(잔차 하위):")
        print(res["low_outlier"][cols].to_string(index=False))

        # 3. 시각화 저장
        create_visualizations(df, output_dir)

    except Exception as e:
        print(f"[오류 발생] 프로그램 실행 중 문제가 발생했습니다: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()