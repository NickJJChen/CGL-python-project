
# 1CGL 分群建議報告 (統一簡潔版)

## 一、離散型／規格特徵重要性排名（雙目標對照）
根據 `01_01.py` 的增量訓練結果，Slope 與 Crown 的離散型與規格特徵重要性及唯一值統計如下：

| Feature             |   Slope_Importance |   Slope_Full_Rank |   Unique_Count |   Crown_Importance |   Crown_Full_Rank |   Avg_Importance |
|:--------------------|-------------------:|------------------:|---------------:|-------------------:|------------------:|-----------------:|
| Order Thickness     |          0.0671876 |                 5 |            344 |          0.177376  |                 2 |        0.122282  |
| Coater Number       |          0.06334   |                 6 |              3 |          0.114812  |                 4 |        0.0890762 |
| SPM BOT WR DIAMETER |          0.0239551 |                11 |             78 |          0.136394  |                 3 |        0.0801744 |
| Material            |          0.102755  |                 4 |             18 |          0.0380705 |                 6 |        0.0704126 |
| SPM TOP WR DIAMETER |          0.108064  |                 3 |             74 |          0.0287774 |                 8 |        0.0684208 |
| Order Width         |          0.0263409 |                10 |            374 |          0.0143713 |                12 |        0.0203561 |

## 二、關鍵分布觀察
1. **Order Thickness (訂單厚度)**：對 Crown 的重要性極高（0.177，排名第 2），且唯一值（Unique_Count）高達 344，顯示厚度規格對 Crown 品質的影響極為顯著。
2. **Coater Number (塗佈機號)**：對 Slope 和 Crown 皆有穩定且高度的影響力（平均重要性 0.089），最關鍵的是其唯一值僅有 3 種，是非常理想的硬性分群類別特徵。
3. **SPM TOP/BOT WR DIAMETER (工作輥輪徑)**：兩者對雙目標各有側重，SPM TOP 對 Slope 影響力較大，而 SPM BOT 對 Crown 影響較深。兩者輪徑變異約在 70-80 種之間。
4. **Material (材質)**：對 Slope 的影響力（0.103）顯著大於 Crown（0.038），共有 18 種不同材質分類。

## 三、1CGL 分群條件與群數建議
為了將子模型數量嚴格控制，並同時兼顧 Slope（受材質影響大）與 Crown（受厚度與塗佈機影響大）的特性，建議採用以下的混合式分群策略。

## 四、具體分群條件與邏輯
【方案 A】統一簡潔版（5 群，同時兼顧 Slope 與 Crown）：
  1. CQ_Thin_Group     : Material 為 'CQ*' AND Order Thickness < 600   (約 25%) -> 薄板高變異區
  2. CQ_Thick_Coater01 : Material 為 'CQ*' AND Order Thickness >= 600 AND Coater in (0, 1) (約 28%)
  3. CQ_Thick_Coater2  : Material 為 'CQ*' AND Order Thickness >= 600 AND Coater == 2      (約 25%)
  4. CF_Group          : Material 為 'CF*'                              (約 12%)
  5. Other_Group       : 其餘 Material                                  (約 10%)
