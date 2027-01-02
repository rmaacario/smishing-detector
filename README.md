# Smishing detection in Portuguese

A scam detector for SMS, tested on the dataset it was trained on and on scams from somewhere else. It does well on the first test and fails the second. This repository measures the gap and looks for the cause.

![Scams caught by each model on the same dataset and on another dataset](results/recall.svg)

<!-- main -->
| Model | Scams caught, same dataset | Legitimate blocked, per 10,000 | Scams caught, other dataset |
|---|---|---|---|
| Hand-written rule | 94.0% (89 to 96) | 284 (138 to 542) | 0 of 280 |
| TF-IDF + logistic regression | 96.0% (88 to 99) | 134 (19 to 380) | 0 of 280 |
| XLM-R, fine-tuned | 90.0% (75 to 95) | 105 (5 to 321) | 0.6% (0 to 2) |
| TF-IDF + 600 Spanish scams | 93.5% (83 to 97) | 119 (15 to 333) | 16.8% (12 to 22) |
| XLM-R + 600 Spanish scams | 92.8% (85 to 95) | 105 (9 to 309) | 12.6% (9 to 16) |
<!-- /main -->

95% intervals in parentheses, resampling groups of near-duplicate messages. The first two columns come from 2,561 Mozambican messages (552 scams). The last one comes from 280 Portuguese scams reported by users in a separate study, never used for training.

Built with Python, scikit-learn, PyTorch, Transformers (XLM-R), Microsoft Presidio, spaCy, FastAPI, PostgreSQL, Prometheus and Docker.

## What happened

Nearly every scam in the training data asks for a money transfer. A made-up example:

> Boa tarde, aquele valor pode mandar neste numero 84 000 0000, vem em nome de Ana Teste.

The models learn that request well, and a rule that looks for a mobile number next to a money request catches about as many scams, though it blocks about twice as many legitimate messages. A message such as "your account is blocked, open this link" gets a low score, because no scam in the training data looks like it. None of the 552 contains a link.

Adding 600 Spanish scams about banks, deliveries, government and phone companies helps a little. Much of that gain is the model learning that links are suspicious:

<!-- links -->
With Spanish scams added, TF-IDF catches 30.2% of outside scams that have a link and 2.4% of those without one. With links hidden from the model, total outside recall falls from 16.8% to 3.2%.
<!-- /links -->

## Near-duplicates inflate the score

Scammers reuse templates. When copies of the same template fall in both training and test data, the model looks better than it is. This table uses TF-IDF and a threshold set to block at most 1% of legitimate validation messages.

<!-- leakage -->
| Split | Scams caught, five seeds | Legitimate blocked, per 10,000 |
|---|---|---|
| Random | 95.1 to 98.0% | 109.5 to 194.1 |
| Near-duplicates kept together | 91.3 to 94.8% | 199.1 to 229.0 |
<!-- /leakage -->

All other results here keep near-duplicates in the same fold.

## Calibration and threshold

Scores are calibrated on a validation fold (Platt scaling), and the blocking threshold is chosen there too.

<!-- calibration -->
| Model | Calibration error before | After |
|---|---|---|
| TF-IDF | 0.018 | 0.009 |
| XLM-R | 0.034 | 0.010 |
<!-- /calibration -->

The main table uses the threshold that minimizes cost when one wrongly blocked message counts as ten missed scams. A limit of 1% blocked legitimate messages was also tested. It did not hold on the test folds, and I preferred the cost rule after seeing that, so its numbers may be slightly optimistic. Both are in `results/models.json`.

## Personal data

Messages are masked before any model sees them, using Microsoft Presidio with a Portuguese spaCy model and custom recognizers for Mozambican phone numbers, CPF, account numbers and one-time codes. Amounts are kept. The quality of the masking has not been measured yet.

## Service

![The demo page checking four made-up messages](docs/demo.gif)

The TF-IDF model with the Spanish scams also runs as an API with a small demo page. Each message is masked, scored and answered with deliver, review or block. The messages in the recording are made up.

- **Storage:** PostgreSQL keeps each decision with a keyed hash of the message. Only messages sent to review keep their text, masked, for 30 days.
- **Failures:** if the model crashes or takes more than half a second, the message is delivered. If the database is down, the API still answers and marks the decision as not saved. Those decisions are lost, and each answer takes about half a second longer.
- **Shadow mode:** with `SHADOW_MODE=true`, the API records what it would block and delivers everything.
- **Overload:** each copy holds up to 32 messages at a time and answers 503 to the rest.
- **Monitoring:** `/metrics` has Prometheus counters for decisions, failures and latency.

Load test on an Apple M5, with the API, the database and the test client on the same machine. Each row is the median of three rounds of six seconds.

<!-- load -->
| Copies | Requests at a time | Messages per second | Median | 95% within | 99% within |
|---|---|---|---|---|---|
| 1 | 1 | 184 | 5 ms | 7 ms | 7 ms |
| 1 | 8 | 271 | 28 ms | 37 ms | 66 ms |
| 1 | 32 | 278 | 112 ms | 138 ms | 152 ms |
| 2 | 32 | 343 | 90 ms | 126 ms | 140 ms |
| 4 | 32 | 532 | 53 ms | 91 ms | 150 ms |
<!-- /load -->

Two copies are only a little faster than one. I have not looked into what limits them, and the shared machine may be part of it.

## Limits

- The training data covers one country and one type of scam.
- The outside dataset has only scams, so it measures how many are caught and says nothing about wrong blocks.
- Only 31 legitimate messages in the data contain a link. None was blocked, which is too few to trust.
- Some labels conflict: a few scams forwarded to a friend are labelled legitimate. They were kept as they are.
- XLM-R was trained with one random seed, and its outside recall varies a lot between folds.
- The hand-written rule was created after looking at the data.
- The API has no authentication, uses default local passwords unless `POSTGRES_PASSWORD` and `HASH_KEY` are set, and has only run on my computer. This is a personal project and has not seen live traffic.

## Run it

Python 3.12. The data is downloaded from the original sources and is not stored here.

```bash
make setup
make data
make results
make test
```

To start the API and the demo page at http://127.0.0.1:8100, run this after `make setup` and `make data`, with Docker open:

```bash
make service
```

`make load` runs the load test for one copy. For more copies, run `PORTS=8100-8103 docker compose up -d --scale api=4` and pass the ports to `scripts/load_test.py`. `make stop` shuts everything down.

`make results` needs the XLM-R scores. `make train` creates them: ten fine-tuning runs, about 70 minutes on an Apple M5 GPU.

## Data

- Ali et al. (2025), [MOZ-Smishing: A Benchmark Dataset for Detecting Mobile Money Frauds](https://aclanthology.org/2025.africanlp-1.23/).
- Agarwal et al. (2025), [Fishing for Smishing](https://doi.org/10.1145/3730567.3764431), CC BY 4.0. Its Portuguese scams are the outside test and its Spanish scams are the extra training data.

## License

The code is under the [MIT license](LICENSE). The datasets keep their own licenses.
