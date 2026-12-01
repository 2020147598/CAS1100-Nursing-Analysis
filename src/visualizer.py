import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def create_visualizations(df: pd.DataFrame, output_dir: str) -> None:
    """분석 결과 시각화 그래프 3종을 생성하여 파일로 저장한다."""
    os.makedirs(output_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. 상관관계 히트맵 (Heatmap)
    corr_cols = ["H_COMP_1_A_P", "H_COMP_2_A_P", "H_HSP_RATING_9_10", "H_RECMND_DY"]
    labels = ["Nurse Comm (%)", "Doctor Comm (%)", "Rating 9-10 (%)", "Recommend Yes (%)"]
    corr_matrix = df[corr_cols].corr()
    corr_matrix.index = labels
    corr_matrix.columns = labels

    plt.figure(figsize=(7, 5.5))
    sns.heatmap(corr_matrix, annot=True, fmt=".3f", cmap="Blues", vmin=0.5, vmax=1.0)
    plt.title("Correlation Matrix of HCAHPS Communication & Rating Metrics")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig1_correlation_heatmap.png"), dpi=300)
    plt.close()

    # 2. 간호 소통 vs 의사 소통 회귀 산점도 비교 (Regression Plot)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    sns.regplot(
        data=df, x="H_COMP_1_A_P", y="H_HSP_RATING_9_10",
        scatter_kws={"alpha": 0.25, "s": 15, "color": "#1f77b4"},
        line_kws={"color": "#d62728", "label": "OLS Slope = 0.968"}, ax=axes[0]
    )
    axes[0].set_title("Nurse Communication vs. Overall Rating (9-10)")
    axes[0].set_xlabel("Nurses 'Always' Communicated Well (%)")
    axes[0].set_ylabel("Overall Hospital Rating 9-10 (%)")
    axes[0].legend()

    sns.regplot(
        data=df, x="H_COMP_2_A_P", y="H_HSP_RATING_9_10",
        scatter_kws={"alpha": 0.25, "s": 15, "color": "#2ca02c"},
        line_kws={"color": "#d62728", "label": "OLS Slope = 0.371"}, ax=axes[1]
    )
    axes[1].set_title("Doctor Communication vs. Overall Rating (9-10)")
    axes[1].set_xlabel("Doctors 'Always' Communicated Well (%)")
    axes[1].set_ylabel("")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig2_regression_compare.png"), dpi=300)
    plt.close()

    # 3. 간호 소통 상위 25% vs 하위 25% 추천율 박스플롯 (Boxplot)
    q25 = df["H_COMP_1_A_P"].quantile(0.25)
    q75 = df["H_COMP_1_A_P"].quantile(0.75)

    def assign_group(val):
        if val <= q25:
            return f"Bottom 25% (<= {q25:.0f}%)"
        elif val >= q75:
            return f"Top 25% (>= {q75:.0f}%)"
        return "Middle 50%"

    df_plot = df.copy()
    df_plot["Nurse_Group"] = df_plot["H_COMP_1_A_P"].apply(assign_group)
    order = [f"Bottom 25% (<= {q25:.0f}%)", "Middle 50%", f"Top 25% (>= {q75:.0f}%)"]

    plt.figure(figsize=(8, 5.5))
    sns.boxplot(data=df_plot, x="Nurse_Group", y="H_RECMND_DY", hue="Nurse_Group", order=order, palette="Set2", legend=False)
    plt.title("Hospital Recommendation Rate by Nurse Communication Quartile")
    plt.xlabel("Nurse Communication Group")
    plt.ylabel("Definitely Recommend Hospital (%)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig3_quartile_boxplot.png"), dpi=300)
    plt.close()
    print(f"[3/3] 시각화 그래프 3종 저장 완료 -> '{output_dir}/'")