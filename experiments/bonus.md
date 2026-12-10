# Bonus work: lossless compression and speed optimization

The course brief (page 11, section 7, "Bonus (up to 5 %)") awards up to five
extra percent for work beyond the requirements that is done properly, and names
five possible routes. This note covers two of them:

> lossless compression of the final output (run-length or Huffman coding) with
> the measured compression ratio, or speed optimization with measured results.

Both were carried out on the frozen configuration in `configs/final_config.json`
(the same one behind the test results in the report) over the 134 images of the
held-out test split. No parameter was tuned, nothing was selected using the test
split, and the existing pipeline, notebooks, report and tests were not modified.

## 1. Lossless compression of the final output

The final output of the pipeline is a binary crack mask. Two lossless codecs
were implemented for it:

* **Run-length encoding.** The mask is read row-major and encoded as one
  unsigned varint per run of equal pixels, behind a header holding the width,
  the height and the value of the first pixel.
* **Huffman coding.** The same run lengths are entropy coded with a canonical
  Huffman code built from their measured frequencies, with the codebook carried
  in the header.

Both codecs were decoded again and compared with the input: all 134 masks
round-trip exactly, so the compression is lossless and not approximate.

Measured on the 134 test predictions (105,381,888 pixels in total, mean crack
fraction 5.9 %):

| Storage | Total bytes | Bits per pixel (mean) | Ratio vs 1-bit packed | Ratio vs uint8 |
|---|---:|---:|---:|---:|
| uint8, 8 bits per pixel | 105,381,888 | 8.0 | 0.125 | 1.00 |
| bit-packed, 1 bit per pixel | 13,172,736 | 1.0 | 1.00 | 8.0 |
| run-length encoding | 2,959,499 | 0.2247 | **4.45** | **35.6** |
| Huffman coding of run lengths | 2,181,529 | 0.1656 | **6.04** | **48.3** |

Per image, the ratio against the 1-bit packed baseline ranges from 1.18 to 15.6
for run-length coding (median 5.36) and from 2.07 to 17.2 for Huffman coding
(median 6.96). Huffman coding comes out 1.36 times smaller than run-length
coding on the same masks, because the run lengths of a crack mask concentrate on
a few small values.

The baseline that matters here is 1 bit per pixel, because a binary mask is
already one bit of information per pixel. Comparing only against raw uint8 would
overstate the result by a factor of eight, so both baselines are reported.

## 2. Speed optimization with measured results

The frozen pipeline calls `src.segmentation.gradient_masks`, which builds five
edge maps (Roberts, Prewitt, Sobel, Laplacian and Laplacian of Gaussian,
including two percentile passes over the whole image) and then uses only the
Sobel map. `src/pipeline_fast.py` runs the same stages in the same order and
computes only the Sobel map.

Measured stage cost of the reference implementation on 20 test images:

| Stage | Mean time per image | Share of runtime |
|---|---:|---:|
| `gradient_masks` (five edge maps) | 33.9 ms | 51 % |
| `median_filter` (7x7) | 23.2 ms | 35 % |
| `adaptive_threshold` | 6.0 ms | 9 % |
| `contrast_stretch` | 2.0 ms | 3 % |

Measured over all 134 test images, three timed repeats per image, median of the
three reported:

| Implementation | Mean time per image | Total for 134 images | Speedup |
|---|---:|---:|---:|
| `src.pipeline.run_pipeline` (reference) | 64.63 ms | 8.66 s | 1.00x |
| `src.pipeline_fast.run_pipeline_fast` | 34.55 ms | 4.63 s | **1.87x** |

The per-image speedup ranges from 1.73x to 2.01x. Accuracy is unchanged by
construction and verified by measurement: the two implementations produce
**bit-identical predictions on all 134 test images**, so the mean IoU, precision
and recall reported for the frozen pipeline are unaffected.

Timings depend on the machine. These were taken on a single-vCPU Linux container
with Python 3.10.12, NumPy 1.26.4 and OpenCV 4.10.0. The ratio is the portable
number; the absolute milliseconds on another machine will differ.

## What this does and does not show

* Both results come from the real held-out test split, not from a sample, and
  every number in the tables was produced by running the code, not estimated.
* The compression figures describe the masks this pipeline produces. A
  different segmentation method would produce masks with different run-length
  statistics.
* The speed result is a change to what the code computes, not a change to what
  it decides: the predictions are identical, so nothing about the accuracy
  claims in the report moves.
* Neither result addresses accuracy. The pipeline still scores far below the
  fixed global-threshold baseline on this dataset, as the report says.

## Files in this package

| Path | What it is |
|---|---|
| `src/compression.py` | Run-length and Huffman codecs plus the size measurement |
| `src/compression_cli.py` | Measures both codecs on a split and verifies the round trip |
| `src/pipeline_fast.py` | Output-identical fast path for the frozen Pipeline B |
| `src/speed_cli.py` | Times the reference against the fast path and checks the predictions match |
| `tests/test_compression.py` | Round-trip and size tests for both codecs |
| `tests/test_pipeline_fast.py` | Checks the fast path against the reference pipeline |
| `experiments/bonus.md` | This note |

The two new test modules run with the existing suite, `python -m unittest
discover -s tests -v`, and do not need the dataset.

## How to reproduce

The dataset folders are not in the repository, so each command takes the path to
the local `rgb/` and `BW/` folders, exactly like `src.evaluate_cli`:

```bash
python -m src.compression_cli --dataset-root path/to/CrackDataset --split-csv test_set.csv
python -m src.speed_cli --dataset-root path/to/CrackDataset --split-csv test_set.csv --repeats 3
```

`src.compression_cli` stops with an error if any mask fails to decode back to
its input, and `src.speed_cli` stops with an error if any prediction differs
from the reference implementation, so neither table can be produced from a run
that broke either guarantee.

## Note on AI assistance

This work was produced with AI assistance (Instinct), and the course brief
requires AI use to be declared. Every number above was produced by running the
code in this package rather than estimated, and the commands are listed so each
result can be re-run and explained in the Week 14 discussion.
