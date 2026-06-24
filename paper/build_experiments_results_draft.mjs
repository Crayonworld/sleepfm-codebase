import fs from "node:fs";
import path from "node:path";

const repoRoot = path.resolve(import.meta.dirname, "..");
const sourcePath =
  process.env.SLEEPFM_SOURCE_TEX ||
  "C:\\Users\\Crayon\\.codex\\attachments\\c9a05919-37ef-4dad-922e-86e9b4bf06d8\\pasted-text.txt";
const outSectionPath = path.join(repoRoot, "paper", "experiments_results_section.tex");
const outDraftPath = path.join(repoRoot, "paper", "sleepfm_experiments_results_draft.tex");

const source = fs.readFileSync(sourcePath, "utf8");

function extractTableByLabel(label) {
  const labelToken = `\\label{${label}}`;
  const labelIndex = source.indexOf(labelToken);
  if (labelIndex < 0) {
    throw new Error(`Could not find ${labelToken}`);
  }
  const beginTable = source.lastIndexOf("\\begin{table}", labelIndex);
  const beginTableStar = source.lastIndexOf("\\begin{table*}", labelIndex);
  const begin = Math.max(beginTable, beginTableStar);
  if (begin < 0) {
    throw new Error(`Could not find table start for ${labelToken}`);
  }
  const endRegex = /\\end\{table\*?\}/g;
  endRegex.lastIndex = labelIndex;
  const endMatch = endRegex.exec(source);
  if (!endMatch) {
    throw new Error(`Could not find table end for ${labelToken}`);
  }
  return source.slice(begin, endMatch.index + endMatch[0].length);
}

const demographicsTable = extractTableByLabel("tab:cinc_demographics");
const subjectApneaTable = extractTableByLabel("tab:subject_apnea_macro_metrics");
const subjectStageTable = extractTableByLabel("tab:subject_sleep_stage_macro_metrics");

const section = String.raw`\section{Experiments and Results}

\subsection{Dataset and Experimental Setting}

We evaluated the proposed downstream fusion framework on a local CinC 2018 polysomnography (PSG) subset using subject-independent splits. Table~\ref{tab:cinc_demographics} summarizes the pretraining, training, validation, and test partitions. The split contains 223 pretraining subjects, 40 labeled training subjects, 5 validation subjects, and 30 held-out test subjects. All tasks were evaluated on non-overlapping subjects to avoid subject leakage. Each sample corresponds to a 30-s PSG epoch. For sleep apnea analysis, labels were binarized as Normal versus apnea/hypopnea (AH). For sleep staging, epochs were classified into Wake, Stage 1, Stage 2, Stage 3, and REM.

${demographicsTable}

All SleepFM-based experiments used frozen tri-modal epoch embeddings from the respiratory, BAS/sleep-stage, and ECG branches. The main model was an MLP gated fusion head. It projects each available modality embedding into a shared hidden space, predicts softmax-normalized modality weights, and classifies the weighted fused representation. We compared this model with a combined logistic-regression probe on concatenated frozen embeddings. Additional controls included randomly initialized embedding controls with the same downstream heads and a supervised raw-signal EfficientNet CNN baseline for apnea/hypopnea detection.

The primary performance measures were macro AUROC and macro AUPRC. The receiver operating characteristic (ROC) curve measures sensitivity--specificity trade-offs across thresholds, and AUROC summarizes the ranking quality of class probabilities. The precision--recall curve (PRC) is particularly informative under class imbalance because it emphasizes positive predictive value and sensitivity; AUPRC summarizes this curve. For multi-class sleep staging, AUROC and AUPRC were computed per class in a one-versus-rest manner and macro-averaged across classes. Unless otherwise stated, the result analysis below focuses on macro AUROC and macro AUPRC.

\subsection{Subject-Level Performance}

Tables~\ref{tab:subject_apnea_macro_metrics} and~\ref{tab:subject_sleep_stage_macro_metrics} report subject-level test performance, where each test subject contributes one AUROC and one AUPRC value before computing the subject-level mean and variance. For apnea/hypopnea detection, MLP gated fusion achieved a mean subject-level AUROC/AUPRC of 0.831/0.707, compared with 0.826/0.695 for the combined logistic baseline. The gain is modest in AUROC but more visible in AUPRC, indicating that the gated head improves positive-event ranking under the AH class imbalance.

For sleep staging, the subject-level difference was larger. MLP gated fusion reached a mean AUROC/AUPRC of 0.848/0.583, while combined logistic regression reached 0.827/0.551. This suggests that nonlinear gated fusion is especially useful for the five-class staging task, where class boundaries are not purely linearly separable in the concatenated frozen embedding space.

${subjectApneaTable}

${subjectStageTable}

\subsection{Modality Complementarity}

Table~\ref{tab:apnea_modality_complementarity} summarizes the MLP gated fusion results for apnea/hypopnea detection across modality combinations. The respiratory embedding alone achieved the best macro AUROC and macro AUPRC, 0.848 and 0.746, respectively. The tri-modal respiratory+BAS+ECG setting achieved 0.841 AUROC and 0.720 AUPRC. Thus, although the full tri-modal representation remained strong, adding BAS and ECG did not improve apnea detection beyond the respiratory branch in this setting. This pattern is clinically plausible because respiratory effort and oxygen-related information are the most direct signals for AH events, whereas BAS and ECG provide indirect evidence through arousal and autonomic responses.

\begin{table}[t]
\centering
\caption{MLP gated fusion modality complementarity for apnea/hypopnea detection. BAS denotes the SleepFM sleep-stage/brain-activity branch.}
\label{tab:apnea_modality_complementarity}
\setlength{\tabcolsep}{5pt}
\renewcommand{\arraystretch}{1.08}
\begin{tabular}{lcc}
\hline
\textbf{Modalities} & \textbf{Macro AUROC} & \textbf{Macro AUPRC} \\
\hline
Respiratory & \textbf{0.848} & \textbf{0.746} \\
Respiratory + BAS + ECG & 0.841 & 0.720 \\
Respiratory + BAS & 0.833 & 0.732 \\
Respiratory + ECG & 0.822 & 0.717 \\
ECG & 0.608 & 0.545 \\
BAS & 0.590 & 0.539 \\
BAS + ECG & 0.586 & 0.537 \\
\hline
\end{tabular}
\end{table}

Table~\ref{tab:sleep_stage_modality_complementarity} shows the corresponding sleep-staging results. In contrast to apnea/hypopnea detection, the strongest staging result came from respiratory+BAS, with macro AUROC/AUPRC of 0.833/0.581. The tri-modal setting was close at 0.831/0.576, while BAS alone remained substantially stronger than respiratory-only or ECG-only embeddings. These results support the central hypothesis that modality utility is task dependent: respiratory information dominates AH detection, whereas BAS-centered combinations are more informative for sleep staging. They also show that using all modalities is not automatically optimal; a task-matched subset can slightly outperform the full tri-modal combination.

\begin{table}[t]
\centering
\caption{MLP gated fusion modality complementarity for sleep staging. BAS denotes the SleepFM sleep-stage/brain-activity branch.}
\label{tab:sleep_stage_modality_complementarity}
\setlength{\tabcolsep}{5pt}
\renewcommand{\arraystretch}{1.08}
\begin{tabular}{lcc}
\hline
\textbf{Modalities} & \textbf{Macro AUROC} & \textbf{Macro AUPRC} \\
\hline
Respiratory + BAS & \textbf{0.833} & \textbf{0.581} \\
Respiratory + BAS + ECG & 0.831 & 0.576 \\
BAS + ECG & 0.825 & 0.557 \\
BAS & 0.816 & 0.540 \\
Respiratory + ECG & 0.672 & 0.335 \\
Respiratory & 0.623 & 0.298 \\
ECG & 0.618 & 0.279 \\
\hline
\end{tabular}
\end{table}

\subsection{Pretraining and Baseline Comparison}

Table~\ref{tab:pretraining_baselines} compares frozen SleepFM representations with random-control representations and the supervised raw-signal baseline for apnea/hypopnea detection. SleepFM + MLP gated fusion obtained the highest macro AUROC, 0.841, exceeding SleepFM + logistic regression at 0.824. The two SleepFM methods had similar macro AUPRC values, 0.720 for gated fusion and 0.719 for logistic regression, while the gated head improved the AH F1 score from 0.497 to 0.524. In contrast, random-control representations stayed near chance, with macro AUROC and macro AUPRC close to 0.50 regardless of the downstream head. This indicates that the performance comes primarily from the pretrained SleepFM embedding space rather than only from downstream classifier capacity.

The supervised EfficientNet CNN baseline reached a macro AUROC/AUPRC of 0.676/0.590. Although its accuracy was high because the test set was dominated by Normal epochs, its AH recall was extremely low in the full-label comparison. This behavior highlights the risk of training raw-signal supervised models under limited subject-level labels and supports using frozen pretrained PSG representations as a more label-efficient substrate.

\begin{table}[t]
\centering
\caption{Pretraining and baseline comparison for apnea/hypopnea detection.}
\label{tab:pretraining_baselines}
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.08}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lcc}
\hline
\textbf{Method} & \textbf{Macro AUROC} & \textbf{Macro AUPRC} \\
\hline
SleepFM + logistic & 0.824 & 0.719 \\
SleepFM + concat MLP & 0.815 & 0.692 \\
SleepFM + MLP gated fusion & \textbf{0.841} & \textbf{0.720} \\
Random control + logistic & 0.504 & 0.502 \\
Random control + concat MLP & 0.500 & 0.500 \\
Random control + MLP gated fusion & 0.501 & 0.501 \\
Supervised EffNet CNN & 0.676 & 0.590 \\
\hline
\end{tabular}
}
\end{table}

\subsection{Label Efficiency}

Figure~\ref{fig:label_efficiency_auroc} summarizes macro AUROC across labeled-subject fractions. The low-label protocol fixed the validation and test subjects and subsampled only the training subjects at 5\%, 10\%, 25\%, 50\%, and 100\%. At 5\% and 10\% labels, logistic regression was slightly more stable in macro AUROC, especially for apnea/hypopnea detection, where the gated head had larger variation across seeds. From 25\% onward, MLP gated fusion became consistently stronger. For apnea/hypopnea detection, gated fusion improved over logistic regression from 0.737 to 0.780 AUROC at 25\%, from 0.778 to 0.817 at 50\%, and from 0.824 to 0.837 at 100\%. For sleep staging, the same pattern appeared at 25\%, 50\%, and 100\%, with gated fusion reaching AUROC values of 0.783, 0.809, and 0.830, compared with 0.770, 0.791, and 0.823 for logistic regression.

Figure~\ref{fig:sleep_stage_label_efficiency} isolates macro AUROC for the five-class sleep-staging task. With only 5\% and 10\% of labeled training subjects, the gap between logistic regression and MLP gated fusion was small, and the linear probe remained slightly higher. Once the labeled fraction reached 25\%, the gated fusion head began to benefit from the additional sleep-stage labels: AUROC increased from 0.770 to 0.783 at 25\%, from 0.791 to 0.809 at 50\%, and from 0.823 to 0.830 at 100\%. These gains are consistent with the subject-level results in Table~\ref{tab:subject_sleep_stage_macro_metrics}, suggesting that nonlinear fusion is particularly useful for separating the five sleep stages once enough labeled subjects are available.

Macro AUPRC showed a similar but more task-dependent pattern. In apnea/hypopnea detection, MLP gated fusion improved AUPRC at 5\%, 10\%, 25\%, and 50\%, while logistic regression was slightly higher at 100\%. In sleep staging, MLP gated fusion was lower at 5\% and 10\% but higher from 25\% to 100\%. Across both tasks, the supervised raw-signal model was substantially less stable and generally below the SleepFM embedding approaches, especially in low-label settings. These results indicate that frozen pretrained SleepFM embeddings provide a strong label-efficient baseline, while the MLP gated fusion head becomes more beneficial once enough labeled subjects are available to estimate nonlinear modality interactions.

\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{../outputs/tri_modal_sleepfm_experiments/label_efficiency/figures/macro_auroc_vs_label_fraction.pdf}
\caption{Label-efficiency analysis using macro AUROC across labeled-subject fractions for apnea/hypopnea detection and sleep staging.}
\label{fig:label_efficiency_auroc}
\end{figure}

\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{../outputs/tri_modal_sleepfm_experiments/label_efficiency/figures/sleep_stage_macro_auroc_vs_label_fraction.pdf}
\caption{Sleep-staging label-efficiency analysis using macro AUROC across labeled-subject fractions.}
\label{fig:sleep_stage_label_efficiency}
\end{figure}

\subsection{Gate Weight Analysis}

The learned gate weights provide a sample-level description of how the MLP gated fusion head allocates relative importance across modalities. Figure~\ref{fig:apnea_gate_weight_violin} shows the apnea/hypopnea gate-weight distributions by modality. The respiratory branch received the largest average weight in both AH and Normal epochs, approximately 0.52, followed by the BAS/sleep-stage branch at approximately 0.34 and ECG at approximately 0.13. AH epochs had a slightly higher respiratory weight than Normal epochs (0.524 versus 0.522), but the difference was small; the main observation is that the apnea head consistently relied most on respiratory representations.

\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{../outputs/tri_modal_sleepfm_experiments/gate_weight_analysis/figures/gate_weight_violin_plot.pdf}
\caption{By-modality gate-weight distribution for the apnea/hypopnea MLP gated fusion model.}
\label{fig:apnea_gate_weight_violin}
\end{figure}

Figure~\ref{fig:sleep_stage_gate_weight_violin} shows the corresponding by-modality distribution for sleep staging. In this task, the BAS/sleep-stage branch received the largest average weight across true stages. The effect was most pronounced in Stage 3, where the BAS weight reached approximately 0.464, compared with respiratory and ECG weights of approximately 0.255 and 0.281. Wake, Stage 1, Stage 2, and REM also assigned the largest or near-largest weights to BAS, consistent with the modality-complementarity results in Table~\ref{tab:sleep_stage_modality_complementarity}. These gate-weight analyses should be interpreted as model-level associations rather than causal physiological explanations, but they show that the fusion head learns task-dependent and stage-dependent modality allocation patterns.

\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{../outputs/tri_modal_sleepfm_experiments/gate_weight_analysis/figures/sleep_stage_gate_weight_violin_plot.pdf}
\caption{By-modality gate-weight distribution for the sleep-staging MLP gated fusion model.}
\label{fig:sleep_stage_gate_weight_violin}
\end{figure}`;

const sectionStart = source.indexOf("\\section{Experiments and Results}");
const discussionStart = source.indexOf("\\section{Discussion and Conclusion}", sectionStart);
if (sectionStart < 0 || discussionStart < 0) {
  throw new Error("Could not find section replacement boundaries.");
}

fs.writeFileSync(outSectionPath, `${section}\n`, "utf8");
const draft = `${source.slice(0, sectionStart)}${section}\n\n${source.slice(discussionStart)}`;
fs.writeFileSync(outDraftPath, draft, "utf8");

console.log(`Wrote ${outSectionPath}`);
console.log(`Wrote ${outDraftPath}`);
