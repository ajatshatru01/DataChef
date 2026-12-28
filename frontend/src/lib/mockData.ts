import type { AgentStepName, CandidateFinding, Finding } from "../types/datachef";

const CORRELATION_HEATMAP_JSON = JSON.stringify({
  data: [
    {
      type: "heatmap",
      x: ["sales", "quantity", "discount", "profit"],
      y: ["sales", "quantity", "discount", "profit"],
      z: [
        [1.0, 0.04, -0.02, 0.96],
        [0.04, 1.0, 0.01, 0.03],
        [-0.02, 0.01, 1.0, -0.18],
        [0.96, 0.03, -0.18, 1.0],
      ],
      zmin: -1,
      zmax: 1,
      colorscale: [
        [0, "#7d7c76"],
        [0.5, "#18181d"],
        [1, "#3b6e9c"],
      ],
      text: [
        ["1.00", "0.04", "-0.02", "0.96"],
        ["0.04", "1.00", "0.01", "0.03"],
        ["-0.02", "0.01", "1.00", "-0.18"],
        ["0.96", "0.03", "-0.18", "1.00"],
      ],
      texttemplate: "%{text}",
      hoverongaps: false,
    },
  ],
  layout: {
    title: { text: "Pairwise Pearson Correlation Matrix" },
    xaxis: { side: "bottom" },
    yaxis: { autorange: "reversed" },
  },
});

const OUTLIER_BOXPLOT_JSON = JSON.stringify({
  data: [
    {
      type: "box",
      name: "sales",
      y: [
        22, 34, 41, 49, 58, 63, 72, 81, 90, 96, 108, 114, 121, 134, 146, 159, 178, 195,
        214, 240, 275, 312, 348, 392, 460, 520, 610, 2850, 3400,
      ],
      boxpoints: "outliers",
      marker: { color: "#3b6e9c", size: 6 },
      line: { color: "#b4b3ac", width: 1.5 },
    },
  ],
  layout: {
    title: { text: "Sales Distribution & Tukey IQR Outliers" },
    yaxis: { title: "sales (USD)" },
  },
});

export function createMockConversationalFinding(question: string, sessionId: string): Finding {
  const q = question.toLowerCase();
  const isOutlier = q.includes("outlier") || q.includes("anomal");
  const isCorr = q.includes("correlat") || q.includes("relation");
  const now = new Date().toISOString();

  if (isCorr) {
    return {
      finding_id: `mock-corr-${Date.now()}`,
      session_id: sessionId,
      dataset_fingerprint: "mock-e94a12c8",
      trigger: "conversational",
      question,
      conclusion:
        "Sales and profit exhibit a very strong positive linear correlation (r = 0.960), while discount shows a weak negative relationship with profit (r = -0.180). Quantity appears statistically independent of order sales.",
      evidence: [
        {
          call_id: "call_corr_01",
          turn_index: 1,
          tool_name: "get_correlation",
          arguments: { columns: ["sales", "quantity", "discount", "profit"], method: "pearson" },
          result_summary: JSON.stringify(
            {
              method: "pearson",
              pairs: [
                { col_a: "sales", col_b: "profit", r: 0.96, p_value: 0.0001 },
                { col_a: "discount", col_b: "profit", r: -0.18, p_value: 0.0004 },
                { col_a: "sales", col_b: "quantity", r: 0.04, p_value: 0.312 },
              ],
            },
            null,
            2
          ),
          result_data: {
            method: "pearson",
            sales_profit_r: 0.96,
            discount_profit_r: -0.18,
            sales_quantity_r: 0.04,
            n_rows: 600,
          },
          chart_json: CORRELATION_HEATMAP_JSON,
          execution_time_ms: 14,
          execution_succeeded: true,
          is_primary: true,
        },
      ],
      tool_call_log: [
        {
          call_id: "call_corr_01",
          turn_index: 1,
          tool_name: "get_correlation",
          arguments: { columns: ["sales", "quantity", "discount", "profit"], method: "pearson" },
          result_summary: "Computed 4x4 Pearson matrix across 600 rows.",
          result_data: { sales_profit_r: 0.96, discount_profit_r: -0.18, sales_quantity_r: 0.04 },
          execution_time_ms: 14,
          validation_passed: true,
          execution_succeeded: true,
          timestamp: now,
        },
      ],
      interpretation:
        "Because profit is largely margin-driven relative to order revenue, high correlation with sales is expected. However, the negative slope on discount indicates promotional markdowns erode unit profitability across segments without driving larger basket sizes.",
      limitations: [
        "Pearson r captures linear association only; extreme sales outliers (e.g., $2,850 and $3,400) inflate linear fit.",
        "Correlation does not establish causal pricing elasticity.",
      ],
      unverified_numerical_claims: [],
      numerical_claims: [
        { metric_name: "sales_profit_r", value: 0.96, unit: "r", source_call_id: "call_corr_01", result_path: "sales_profit_r" },
        { metric_name: "discount_profit_r", value: -0.18, unit: "r", source_call_id: "call_corr_01", result_path: "discount_profit_r" },
        { metric_name: "sales_quantity_r", value: 0.04, unit: "r", source_call_id: "call_corr_01", result_path: "sales_quantity_r" },
      ],
      tool_call_count: 1,
      turn_count: 2,
      hit_limit: false,
      model_id: "gemma4 (preview)",
      provider: "preview",
      temperature: 0.2,
      created_at: now,
    };
  }

  if (isOutlier) {
    return {
      finding_id: `mock-out-${Date.now()}`,
      session_id: sessionId,
      dataset_fingerprint: "mock-e94a12c8",
      trigger: "conversational",
      question,
      conclusion:
        "Tukey IQR fencing detects 28 candidate outliers (4.67% of rows) above the upper fence of $318.45, dominated by two extreme spikes at $2,850.00 and $3,400.00.",
      evidence: [
        {
          call_id: "call_out_01",
          turn_index: 1,
          tool_name: "detect_outliers",
          arguments: { column: "sales", method: "both", max_results: 20 },
          result_summary: JSON.stringify(
            {
              column: "sales",
              n_outliers_iqr: 28,
              outlier_pct: 4.67,
              upper_fence: 318.45,
              max_value: 3400.0,
              second_max: 2850.0,
            },
            null,
            2
          ),
          result_data: {
            n_outliers_iqr: 28,
            outlier_pct: 4.67,
            upper_fence: 318.45,
            max_value: 3400.0,
            second_max: 2850.0,
          },
          chart_json: OUTLIER_BOXPLOT_JSON,
          execution_time_ms: 9,
          execution_succeeded: true,
          is_primary: true,
        },
      ],
      tool_call_log: [
        {
          call_id: "call_out_01",
          turn_index: 1,
          tool_name: "detect_outliers",
          arguments: { column: "sales", method: "both", max_results: 20 },
          result_summary: "Detected 28 IQR outliers (max=3400.0).",
          result_data: { n_outliers_iqr: 28, outlier_pct: 4.67, upper_fence: 318.45, max_value: 3400.0 },
          execution_time_ms: 9,
          validation_passed: true,
          execution_succeeded: true,
          timestamp: now,
        },
      ],
      interpretation:
        "Right-skewed revenue distributions naturally produce tail values above 1.5× IQR. However, the two observations exceeding $2,800 stand more than 8× above the fence and should be audited as potential bulk B2B invoices or data-entry duplicates before fitting regression models.",
      limitations: [
        "IQR assumes moderately symmetric quartiles and can over-flag skewed exponential distributions.",
      ],
      unverified_numerical_claims: ["~8x above the fence"],
      numerical_claims: [
        { metric_name: "n_outliers_iqr", value: 28, unit: "rows", source_call_id: "call_out_01", result_path: "n_outliers_iqr" },
        { metric_name: "outlier_pct", value: 4.67, unit: "%", source_call_id: "call_out_01", result_path: "outlier_pct" },
        { metric_name: "upper_fence", value: 318.45, unit: "USD", source_call_id: "call_out_01", result_path: "upper_fence" },
        { metric_name: "max_value", value: 3400, unit: "USD", source_call_id: "call_out_01", result_path: "max_value" },
      ],
      tool_call_count: 1,
      turn_count: 2,
      hit_limit: false,
      model_id: "gemma4 (preview)",
      provider: "preview",
      temperature: 0.2,
      created_at: now,
    };
  }

  return {
    finding_id: `mock-grp-${Date.now()}`,
    session_id: sessionId,
    dataset_fingerprint: "mock-e94a12c8",
    trigger: "conversational",
    question,
    conclusion:
      "Average order value peaks in Electronics ($214.80) and Home & Kitchen ($162.40), compared with Books ($68.40). A Kruskal–Wallis test indicates statistically significant differences across categories (p = 0.0012, max |Cohen's d| = 0.64).",
    evidence: [
      {
        call_id: "call_grp_01",
        turn_index: 1,
        tool_name: "compare_groups",
        arguments: { numeric_col: "sales", group_col: "category", run_kruskal: true, top_groups: 10 },
        result_summary: JSON.stringify(
          {
            groups: [
              { group: "Electronics", mean: 214.8, median: 158.2, count: 124 },
              { group: "Home & Kitchen", mean: 162.4, median: 121.5, count: 118 },
              { group: "Apparel", mean: 128.9, median: 98.4, count: 122 },
              { group: "Beauty", mean: 96.3, median: 74.0, count: 115 },
              { group: "Books", mean: 68.4, median: 54.2, count: 121 },
            ],
            kruskal_wallis: { statistic: 18.04, p_value: 0.0012 },
            max_cohens_d: 0.64,
          },
          null,
          2
        ),
        result_data: {
          groups: [
            { group: "Electronics", mean: 214.8, median: 158.2, count: 124 },
            { group: "Home & Kitchen", mean: 162.4, median: 121.5, count: 118 },
            { group: "Apparel", mean: 128.9, median: 98.4, count: 122 },
            { group: "Beauty", mean: 96.3, median: 74.0, count: 115 },
            { group: "Books", mean: 68.4, median: 54.2, count: 121 },
          ],
          mean_electronics: 214.8,
          mean_books: 68.4,
          p_value: 0.0012,
          max_cohens_d: 0.64,
        },
        execution_time_ms: 18,
        execution_succeeded: true,
        is_primary: true,
      },
    ],
    tool_call_log: [
      {
        call_id: "call_grp_01",
        turn_index: 1,
        tool_name: "compare_groups",
        arguments: { numeric_col: "sales", group_col: "category", run_kruskal: true, top_groups: 10 },
        result_summary: "Compared 5 category groups; Kruskal–Wallis p = 0.0012.",
        result_data: { mean_electronics: 214.8, mean_books: 68.4, p_value: 0.0012, max_cohens_d: 0.64 },
        execution_time_ms: 18,
        validation_passed: true,
        execution_succeeded: true,
        timestamp: now,
      },
    ],
    interpretation:
      "The gap between Electronics and Books persists across both mean and median values, suggesting structural ticket-size differences rather than isolated outlier inflation. Segment-level discounting should be reviewed separately before generalizing margin forecasts.",
    limitations: [
      "Sample dataset preview replay (Design Preview / Mock Mode active).",
      "Kruskal–Wallis confirms at least one stochastic difference but does not adjust pairwise post-hoc alpha.",
    ],
    unverified_numerical_claims: [],
    numerical_claims: [
      { metric_name: "mean_electronics", value: 214.8, unit: "USD", source_call_id: "call_grp_01", result_path: "mean_electronics" },
      { metric_name: "mean_books", value: 68.4, unit: "USD", source_call_id: "call_grp_01", result_path: "mean_books" },
      { metric_name: "p_value", value: 0.0012, unit: "p", source_call_id: "call_grp_01", result_path: "p_value" },
      { metric_name: "max_cohens_d", value: 0.64, unit: "d", source_call_id: "call_grp_01", result_path: "max_cohens_d" },
    ],
    tool_call_count: 1,
    turn_count: 2,
    hit_limit: false,
    model_id: "gemma4 (preview)",
    provider: "preview",
    temperature: 0.2,
    created_at: now,
  };
}

export function createMockDiscoveryFinding(cand: CandidateFinding, sessionId: string): Finding {
  const base = createMockConversationalFinding(cand.description, sessionId);
  return {
    ...base,
    finding_id: `mock-disc-${cand.index}-${Date.now()}`,
    trigger: "discovery",
    question: `[${cand.check_type.toUpperCase()}] ${cand.description}`,
  };
}

export async function replayMockInvestigation(
  onStep: (step: AgentStepName, payload: Record<string, unknown>) => void,
  signal?: AbortSignal
): Promise<void> {
  const sequence: Array<{ step: AgentStepName; payload: Record<string, unknown>; ms: number }> = [
    { step: "planning", payload: { turn: 1 }, ms: 420 },
    { step: "validating", payload: { tool: "compare_groups" }, ms: 300 },
    { step: "executing", payload: { tool: "compare_groups", arguments: { numeric_col: "sales", group_col: "category" } }, ms: 560 },
    { step: "evaluating", payload: { tool: "compare_groups", exec_ms: 18 }, ms: 380 },
    { step: "composing", payload: {}, ms: 460 },
  ];

  for (const item of sequence) {
    if (signal?.aborted) return;
    onStep(item.step, item.payload);
    await new Promise((resolve) => setTimeout(resolve, item.ms));
  }
}
