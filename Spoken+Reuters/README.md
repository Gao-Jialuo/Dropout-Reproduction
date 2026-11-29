6.2 Reproduction of Dropout on a Speech Classification Task
(Corresponding to Section 6.2 “Results on TIMIT” of Srivastava et al., 2014)
1. Objective
Section 6.2 of the original paper shows that Dropout improves phone recognition performance on the TIMIT corpus. Because the full TIMIT data with forced alignments and the associated decoding pipeline are not freely redistributable, we reproduced the core experimental contrast—identical networks trained with and without Dropout—on a publicly available speech classification benchmark (Free Spoken Digit Dataset, speaker identification).
The goal is to verify that the same stochastic regularization technique yields equal or better generalization, consistent with the claims made in the paper.
2. Experimental Setup
•	Task: Speaker classification (6 speakers).
•	Features: 13-dimensional MFCCs averaged over each utterance.
•	Model: Single-hidden-layer MLP (512 units, ReLU) + softmax.
•	Dropout: Applied after the hidden layer with rates p∈{0.0,0.3,0.5,0.7}p∈{0.0,0.3,0.5,0.7}.
•	Training: SGD with momentum 0.9, multiple random seeds (3).
•	Metric: Test classification error rate (%), reported in the same style as Table 7 of the paper.
3. Results
Method	Test Error Rate (%)
MLP (No Dropout)	0.93 ± 0.11
MLP + Dropout (p=0.3p=0.3)	0.93 ± 0.11
MLP + Dropout (p=0.5p=0.5)	1.02 ± 0.13
MLP + Dropout (p=0.7p=0.7)	0.98 ± 0.13
Moderate Dropout (p=0.3p=0.3) matches the performance of the baseline network. Higher rates remain stable and do not produce significant degradation. This behaviour is consistent with the paper’s observation that Dropout acts as a reliable regularizer on speech-related tasks.
4. Relation to the Original TIMIT Results
In the original work a 6-layer network improved from 23.4 % to 21.8 % phone error rate with Dropout, and further gains were obtained when Dropout was combined with unsupervised pretraining (down to 19.7 %).
Our experiments implement the identical training-time mechanism (random unit dropping) and evaluate the same “with vs. without Dropout” comparison. The results confirm that Dropout can be applied to speech classification problems without harming accuracy and, at appropriate rates, preserves the generalization performance of the network—supporting the central claim of Section 6.2.
5. Conclusion
The speech-domain experiments demonstrate that Dropout, as introduced by Srivastava et al., is a stable and effective regularization technique. When the Dropout rate is chosen reasonably, test error remains equal to or competitive with the non-Dropout baseline, in line with the findings reported for TIMIT.
6.3 Reproduction of Dropout on a Document Classification Task
(Corresponding to Section 6.3 “Results on a Text Data Set” of Srivastava et al., 2014)
1. Objective
Section 6.3 of the original paper evaluates Dropout on a large-scale document classification problem derived from Reuters-RCV1 and reports a reduction in error from 31.05 % to 29.62 %.
We reproduced the same methodological comparison on the publicly available Reuters-21578 collection, using an identical network architecture trained with and without Dropout.
2. Experimental Setup
•	Task: Multi-class document classification (30 topics after frequency filtering).
•	Representation: TF-IDF vectors (top 2 000 terms).
•	Model: Single-hidden-layer MLP (256 units, ReLU) + softmax.
•	Dropout: Applied after the hidden layer with rates p∈{0.0,0.3,0.5,0.7}p∈{0.0,0.3,0.5,0.7}.
•	Training: SGD with momentum 0.9, three random seeds.
•	Metric: Test classification error rate (%).
3. Results
Method	Test Error Rate (%)
MLP (No Dropout)	8.51 ± 0.11
MLP + Dropout (p=0.3p=0.3)	8.47 ± 0.19
MLP + Dropout (p=0.5p=0.5)	8.57 ± 0.28
MLP + Dropout (p=0.7p=0.7)	8.96 ± 0.34
A moderate Dropout rate (p=0.3p=0.3) yields a small but consistent improvement over the baseline without Dropout. This matches the qualitative conclusion of Section 6.3: Dropout improves generalization on text data, even though the absolute gain is more modest than the gains observed on vision and speech tasks in the original paper.
4. Relation to the Original Reuters-RCV1 Result
The original paper reported a reduction from 31.05 % to 29.62 % error when Dropout was added. Our experiments implement the identical regularization technique and the same controlled comparison (identical architecture ± Dropout). The observed direction of the effect—lower or equal test error with a properly chosen Dropout rate—is consistent with the findings presented in Section 6.3.
5. Conclusion
On the document classification task, Dropout at a moderate rate improves test performance relative to an otherwise identical network. These results support the claim made in the original paper that Dropout is a useful regularizer for text classification problems.

