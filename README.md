# 2026 POSTECH OIBC Big Data Challenge

제6회 POSTECH·KAIST·UNIST AI & 데이터사이언스 경진대회 × 2026 POSTECH OIBC Big Data Challenge에 4명이 한 팀(스타벅스 전기도둑들)으로 참가해 학부 부문 최우수상(최종 순위 전체 2위)을 받았다. 태양광 발전소 253곳의 다음 날 발전량을 시간마다 맞히는 대회였고, 10월 초부터 11월 13일 마감까지 6주 정도 붙잡고 있었다.

코드는 [src/](src/)에 올렸다.

## 대회

전력시장에는 여러 발전소를 하나로 묶어 다음 날 발전량을 미리 알리고, 얼마나 맞혔는지에 따라 돈을 받는 제도가 있다. 이 대회는 그걸 본떴다. 발전소 253곳을 두 묶음으로 나누고, 묶음마다 다음 날 24시간의 발전량을 예측하는데, 전날 오후 5시까지 나온 정보만 쓸 수 있다.

| | |
|---|---|
| 문제 | 발전소 253곳을 두 묶음으로 나누고, 묶음마다 다음 날 시간별 발전량 합계를 예측 |
| 점수 | 예측이 실제와 어긋난 만큼 받을 돈(정산금)이 깎인다 |
| 평가 기간 | 2025년 6월 ~ 2026년 5월 (8,760시간 × 2묶음) |
| 제출 | 하루 3번, 전체 20번 |
| 주어진 자료 | 발전소 정보, 학습 기간 발전량과 관측 날씨, 예보사 두 곳(A·B)의 날씨 예보, 전력 가격 |
| 결과 | 최우수상 (학부 부문), 최종 순위 전체 2위 |
| 참가 | 665팀 |

점수는 정산금 $`S`$다. 실제로 만든 전기를 그 시간의 전력 가격(SMP)으로 판 돈에서, 예측이 틀린 양에 가격을 곱한 벌점을 뺀다.

```math
S=\sum_{g}\sum_{t}\mathrm{SMP}_t\,y_{g,t}\;-\;0.1\sum_{g}\sum_{t}\mathrm{SMP}_t\,k_t\,\bigl|\hat y_{g,t}-y_{g,t}\bigr|
```

$`g`$는 묶음(G1·G2), $`t`$는 시각, $`y`$는 실제 발전량, $`\hat y`$는 예측이다. 해가 가장 강한 11시에서 15시 사이는 $`k_t=3`$이라서 같은 양을 틀려도 벌점이 세 배다(나머지 시간은 1). 첫 항은 예측과 상관없으니, 결국 가격을 곱한 오차의 합을 줄이는 문제였다.

최종 점수는 **6,481,549,753원**.

## 내가 한 것

모델 쪽에서는 기초 모델을 발전시키는 일과, 모델 9개를 하루 총량과 시간 패턴으로 나눠 섞는 앙상블 작업을 팀원들과 같이 했다. 그 위에 공개 기상 모델 예보를 받아서 모델에 붙이는 일, 마지막에 여러 예측을 합치고 보정하는 부분도 맡았다. 제출 파일 관리와, 마감 뒤에 빈 환경에서 결과를 처음부터 다시 만들어 보는 재현 확인도 했다.

## 어떻게 풀었나

```
데이터 → 묶음 나누기 → 모델 9개 → 앙상블 → 기상 모델 3종 결합 → 후처리
```

아래에서 $`d`$는 날이고, $`T_{g,d}=\sum_{t\in d}\hat y_{g,t}`$는 묶음 $`g`$의 그날 예측을 모두 더한 하루 총량이다.

**데이터.** 대회가 준 날씨 예보는 발전소 근처 관측 지점 한 곳의 값이다. 그 지점 위 하늘만 알 뿐, 구름 띠가 어디에서 어디로 지나가는지는 알 수 없다. 기상청과 미국·유럽 기관은 슈퍼컴퓨터로 대기 전체를 계산한 예보(수치예보)를 공개한다(기상청 UM, 미국 GFS·GEFS, 유럽 CAMS). 여기서 한반도를 감싸는 상자(북위 33°에서 38.75°, 동경 124.5°에서 130.5°)를 잘라 6×6 칸으로 나누고, 칸마다 평균을 냈다.

```math
u_{k,t}=\frac{1}{|\Omega_k|}\sum_{p\in\Omega_k}u_{p,t},\qquad k=1,\dots,36
```

$`u_{p,t}`$는 격자점 $`p`$의 예보 값(일사량 등)이고, $`\Omega_k`$는 $`k`$번째 칸에 든 격자점이다. 이렇게 만든 36칸짜리 지도를 모든 발전소 모델에 똑같이 넣었다. 팀에서는 '구름 지도'라고 불렀다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/cloud_map_dark.png">
  <img src="assets/cloud_map.png" width="100%" alt="기상청 UM 일사량 예보를 원래 격자와 6×6 칸 평균으로 그린 지도. 2024년 5월 14일 맑은 날과 5월 12일 남동쪽에 구름이 낀 날">
</picture>

<sub>자료: 기상청 API허브 UM 지역모델 예보(전날 00Z 실행). 해안선: Natural Earth.</sub>

칸으로 줄여도 구름이 어디에 있는지는 그대로 남는다. 기상청 UM 예보로 만든 칸만 넣어도 발전소별 모델의 검증 오차가 3% 정도 줄었다.

**묶음 나누기.** 253곳을 어떻게 두 묶음으로 나누느냐도 점수에 영향을 준다. 벌점은 묶음마다 따로 매긴다. 어느 시각에 G1은 10만큼 많게, G2는 10만큼 적게 예측했다면 벌점은 10 + 10 = 20이다. 두 묶음을 합쳐서 냈다면 오차가 서로 지워져 0이었을 것이다. 식으로 쓰면 이렇다.

```math
|e_{1,t}|+|e_{2,t}|\;\ge\;|e_{1,t}+e_{2,t}|,\qquad e_{g,t}=\hat y_{g,t}-y_{g,t}
```

두 묶음이 같은 방향으로 틀릴 때만 등호가 성립한다. 그래서 두 묶음이 각각 전체를 줄여 놓은 모양이 되도록, 즉 같은 날씨에 같은 방향으로 틀리도록 나눴다. 가까운 발전소끼리 5개 지역으로 묶고(용량을 반영한 KMeans), 지역마다 큰 발전소부터 G1과 G2에 번갈아 넣었다. 하루 발전 패턴이 거의 같은 발전소 쌍(낮 시간 이용률 상관 0.995 이상)은 한쪽에 몰리지 않게 일부러 다른 묶음에 넣었다.

**모델 9개.** 발전소마다 발전량을 예측해서 더하는 부스팅 트리(결정 트리를 여러 개 이어 붙인 모델) 하나, 묶음 합계를 바로 예측하는 부스팅 트리 둘, 신경망 여섯이다.

**앙상블.** 여러 모델을 섞을 때 하루에 '얼마나' 나오는지(하루 총량)와 하루 중 '언제' 나오는지(시간 모양)를 따로 섞었다. 하루 총량을 잘 맞히는 모델과 시간대별 모양을 잘 맞히는 모델이 달랐기 때문이다. 모델 $`m`$의 예측을 $`\hat y^{(m)}`$이라 하고, 총량을 위한 섞는 비율 $`\alpha`$와 모양을 위한 비율 $`\beta`$를 따로 뒀다.

```math
\hat y^{L}_{g,t}=\sum_{m}\alpha_m\,\hat y^{(m)}_{g,t},\qquad
\hat y^{S}_{g,t}=\sum_{m}\beta_m\,\hat y^{(m)}_{g,t},\qquad
\hat y_{g,t}=\hat y^{S}_{g,t}\cdot\frac{\sum_{t'\in d}\hat y^{L}_{g,t'}}{\sum_{t'\in d}\hat y^{S}_{g,t'}}
```

$`\hat y^{S}`$의 시간 모양은 그대로 두고, 하루 합만 $`\hat y^{L}`$의 하루 합에 맞춰 늘리거나 줄인 것이다. 예를 들어 $`\hat y^{L}`$의 하루 합이 100 kWh, $`\hat y^{S}`$의 하루 합이 80 kWh이고 그중 12시가 15%라면, 최종 예측의 12시 값은 100 × 15% = 15 kWh다. $`\alpha`$와 $`\beta`$는 검증 기간 점수가 가장 좋아지도록 골랐다. 하루 총량은 트리 쪽이 잘 맞혔고, 시간 모양은 신경망 비중이 더 컸다.

이런 앙상블을 재료와 비율을 조금씩 달리해 여섯 개(계열 $`f`$) 만들고, 같은 방식으로 한 번 더 합쳤다. 하루 총량은 여섯 개의 평균, 시간 모양은 그중 네 개($`\mathcal S`$)의 모양을 평균했다.

```math
\hat y_{g,t}=\Bigl(\frac{1}{6}\sum_{f=1}^{6}T^{f}_{g,d}\Bigr)\cdot\frac{1}{4}\sum_{f\in\mathcal S}\frac{\hat y^{f}_{g,t}}{T^{f}_{g,d}}
```

**기상 모델 3종 결합.** 지금까지의 모델은 기상청 UM 예보를 보고 배웠다. 그런데 기상청 예보 제공이 2026년 3월 말에 끝나서, 평가 기간 마지막 두 달(2026년 4·5월)은 UM 없이 예측해야 했다. 그래서 다른 예보를 넣은 버전을 두 개 더 만들었다. 하나는 UM 자리에 영국 기상청 예보(UK)를 넣은 버전이고, 다른 하나는 UM 일사량 자리에 유럽중기예보센터(ECMWF)의 AI 날씨 모델 예보(AIFS)를 넣은 버전이다.

영국 예보는 날마다 믿을지 말지를 정했다. 최근 30일 동안 영국 예보와 기상청 예보가 '얼마나 맑을지'를 비슷하게 봤다면, 그날은 영국 예보도 믿을 만하다고 봤다. $`\kappa`$는 맑음 지수로, 예보한 직달 일사를 대기 밖에서 들어오는 햇빛의 양으로 나눈 하루 값이다. 클수록 맑다는 뜻이다. 합은 최근 30일 중 두 예보가 다 있는 날(10일 이상)만 더한다.

```math
\rho_d=\frac{\sum_{d'=d-30}^{d-1}\kappa^{\mathrm{UK}}_{d'}}{\sum_{d'=d-30}^{d-1}\kappa^{\mathrm{UM}}_{d'}},\qquad
\mathcal D_{\mathrm{UK}}=\{\,d:\ 0.95\le\rho_d\le1.05\,\}
```

두 예보의 차이가 5% 안이면($`\rho`$가 0.95와 1.05 사이) 그날을 '영국 예보를 믿는 날'($`\mathcal D_{\mathrm{UK}}`$)로 정했다. 기상청 예보가 끊긴 뒤(직전 3일 동안 UM이 하나도 없는 날)는 비교할 수 없으니 이 날들도 넣었다. 그렇게 137일이 됐다. 평소에는 두 버전을 반씩 평균하고, 이 날들만 하루 총량을 영국 버전 것으로 바꿨다.

```math
\bar y=\tfrac12\bigl(\hat y^{\mathrm{UM}}+\hat y^{\mathrm{UK}}\bigr),\qquad
\hat y_{g,t}=\begin{cases}\bar y_{g,t}\cdot T^{\mathrm{UK}}_{g,d}\,/\,\bar T_{g,d}, & d\in\mathcal D_{\mathrm{UK}}\\ \bar y_{g,t}, & d\notin\mathcal D_{\mathrm{UK}}\end{cases}
```

AIFS는 6시간 간격 예보라 시간별 모양을 맞히기엔 거칠어서 하루 총량에만 썼다. AIFS 버전은 다른 버전보다 전체적으로 조금 많게 또는 적게 예측할 수 있어서, 최근 30일 하루 총량의 비 $`c`$로 그 차이를 먼저 맞춘 뒤 섞었다. 영국 예보를 믿는 날은 AIFS를 1/3, 나머지 날은 2/3만큼 섞었다.

```math
T'_{g,d}=(1-a_d)\,T_{g,d}+a_d\,c_{g,d}\,T^{\mathrm{AIFS}}_{g,d},\qquad
c_{g,d}=\frac{\sum_{d'=d-30}^{d-1}T_{g,d'}}{\sum_{d'=d-30}^{d-1}T^{\mathrm{AIFS}}_{g,d'}},\qquad
a_d=\begin{cases}1/3, & d\in\mathcal D_{\mathrm{UK}}\\ 2/3, & d\notin\mathcal D_{\mathrm{UK}}\end{cases}
```

$`c`$를 계산할 날이 10일보다 적거나 값이 0.5와 2 사이를 벗어나면 맞추지 않고 1로 뒀다. 섞은 뒤에는 그날 모든 시간에 같은 비율 $`T'/T`$를 곱해서 시간 모양은 그대로 뒀다.

**후처리.** 전체를 1% 올리되, 구름 한 점 없을 때 나올 수 있는 발전량(청천 발전량)보다는 커지지 않게 잘랐다. 청천 발전량은 발전소별 맑은 날 이용률 $`q_{i,t}`$에 설비 용량을 곱해 묶음 안에서 더한 값이다.

```math
\hat y_{g,t}\leftarrow\min\Bigl(1.01\,\hat y_{g,t},\ \sum_{i\in g}\mathrm{cap}_i\,q_{i,t}\Bigr)
```

앞의 과정을 알고리즘으로 정리하면 이렇다. 실제 제출 파일에 들어간 작은 보정 단계 몇 개는 뺐다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/algorithm_dark.png">
  <img src="assets/algorithm.png" width="100%" alt="Algorithm 1, day-ahead group generation forecast. Line 1 splits the sites into two groups. Lines 2 to 7 run for each of three input versions (UM, UK, AIFS): nine models (3 GBDTs and 6 neural nets) are blended separately for the daily total and the hourly shape in six ensemble variants, and the variants are combined (daily total from the mean of six, shape from the mean of four). Lines 8 to 16 average the UM and UK versions, take the daily total from UK when the 30-day clearness ratio is between 0.95 and 1.05 or UM has been missing for 3 days, and blend in the AIFS daily total with weight 1/3 or 2/3. Line 17 scales by 1.01 and caps at clear-sky generation.">
</picture>

학습 기간 자료로 검증했을 때 오차가 줄어든 정도는 이랬다.

| 한 것 | 오차 감소 |
|---|---|
| 기상청 UM 격자 입력 (발전소별 모델) | 약 3% |
| 영국 기상청 예보 결합 | 1.5~1.8% |
| AIFS 결합 (봄 91일만 검증) | 약 1.1% |

## 코드

전처리부터 세 버전 결합까지, 제출 코드를 정리해서 [src/](src/)에 올렸다. 제출 파일에 들어간 사후 보정 단계(눈, 이슬, 주말, 저녁 같은 조건마다 거는 작은 배율과 마지막 보정)는 뺐다. 그래서 이 코드가 만드는 예측은 실제 제출 파일과 조금 다르다. 대회 자료와 예보 파일은 넣지 않았다.

| 파일 | 내용 |
|---|---|
| [run.py](src/run.py) | 실행기. 버전마다 전처리, 모델, 묶음 나누기를 돌리고 마지막에 세 버전을 합친다 |
| [features.py](src/features.py) | 전처리. 대회 자료와 외부 예보로 입력 표와 신경망 입력을 만든다 |
| [grid_features.py](src/grid_features.py), [gfs_feat.py](src/gfs_feat.py), [cams_feat.py](src/cams_feat.py), [solar.py](src/solar.py) | 외부 예보를 고정 상자와 6×6 칸 값으로 바꾼다 (구름 지도) |
| [grouping.py](src/grouping.py) | 묶음 나누기와 제출 파일 쓰기 |
| [forecast_um.py](src/forecast_um.py) | 모델 9개 학습과 하루 총량, 시간 모양 앙상블 |
| [group_member.py](src/group_member.py) | 묶음 합계를 바로 예측하는 모델 |
| [forecast_uk.py](src/forecast_uk.py), [forecast_aifs.py](src/forecast_aifs.py) | 영국 기상청 버전과 AIFS 버전 |
| [weights.json](src/weights.json) | 내부 검증 해에서 고른 앙상블 비율 |
| [combine.py](src/combine.py) | 세 버전 결합, 1.01 배율과 청천 상한 |

대회 자료는 `data/`에, 날짜별 예보 파일은 `cache/<원천>/`에 두고 이렇게 돌린다.

```
pip install -r requirements.txt
python src/run.py forecast_um
python src/run.py forecast_uk
python src/run.py forecast_aifs
python src/run.py final
```
