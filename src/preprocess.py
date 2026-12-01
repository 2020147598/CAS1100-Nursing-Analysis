import os
import pandas as pd

TARGET_MEASURES = [
    "H_COMP_1_A_P",       # 간호사 소통 "항상 원활" (%)
    "H_COMP_2_A_P",       # 의사 소통 "항상 원활" (%)
    "H_HSP_RATING_9_10",  # 병원 종합 평가 9~10점 (%)
    "H_RECMND_DY",        # 병원 적극 추천 (%)
]

def load_and_preprocess(input_path: str, output_path: str) -> pd.DataFrame:
    """원본 HCAHPS CSV를 로드하여 Wide-format으로 피벗하고 결측치를 정제한다."""
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"입력 데이터 파일을 찾을 수 없습니다: {input_path}")

    df = pd.read_csv(input_path, low_memory=False)
    print(f"[1/3] 원본 데이터 로드 완료: {df.shape[0]:,}행 x {df.shape[1]}열 (병원 {df['Facility ID'].nunique():,}개)")

    # 1. 분석 대상 설문 항목만 필터링
    df_filtered = df[df["HCAHPS Measure ID"].isin(TARGET_MEASURES)].copy()

    # 2. Long-format -> Wide-format 피벗 변환
    pivoted = df_filtered.pivot(
        index=["Facility ID", "Facility Name", "City/Town", "State", "Number of Completed Surveys"],
        columns="HCAHPS Measure ID",
        values="HCAHPS Answer Percent",
    ).reset_index()

    # 3. 문자열 수치 변환('Not Available' -> NaN) 및 결측 병원 제거
    numeric_cols = TARGET_MEASURES + ["Number of Completed Surveys"]
    for col in numeric_cols:
        pivoted[col] = pd.to_numeric(pivoted[col], errors="coerce")

    cleaned = pivoted.dropna(subset=TARGET_MEASURES).copy()
    cleaned.columns.name = None

    # 4. 가공된 입력 데이터 저장 (보고서 및 GitHub 제출용)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cleaned.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"[2/3] 전처리 및 피벗 완료: 유효 병원 {len(cleaned):,}개 -> '{output_path}' 저장됨")

    return cleaned