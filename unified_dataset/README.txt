UNIFIED CAMPUS VISION DATASET

Status: ready only when summary.json and validation.json exist and
BUILD_IN_PROGRESS is absent. Redundant originals are pending cleanup approval; the unified copies passed full validation.
This folder contains independent copies, not links to original files.

LAYOUT
detection/images/train, val       WIDER face-detection images
detection/labels/train, val       Matching YOLO labels; class 0 = face
detection/images/test_unlabelled  WIDER images without local test ground truth
detection/data.yaml               Training config, absolute local dataset path
recognition/train/<subject_id>   48 identity groups for model development
recognition/val/<subject_id>     10 distinct identity groups for calibration
recognition/test/<subject_id>    10 distinct identity groups for final evaluation
tracking/unlabelled/             Original camera and supplementary demo videos
supplementary/unlabelled_stills/ Three supplementary still images
metadata/wider_original/         Original WIDER text/MAT metadata and readme
manifests/                      Source mapping, split assignments and exclusions

SPLIT AND CLEANING RULES
Recognition merges A1/A2/B1 under namespaced IMSFD identity folders, then
shuffles sorted identities using seed 20261120. Identities never cross
train/val/test. This evaluates generalization to held-out people, rather than
using the same classification labels in every split.

In val/test, the recognition manifest marks original training images as
gallery and original testing images as probe. A pretrained embedding model
can enroll the gallery then evaluate probe matches. These are provisional
image groups: separate recording sessions cannot be verified from local data.
Never tune a threshold on test probes. These subjects are not campus IDs.

All source images are decoded and SHA-256 hashed. One copy of identical bytes
is retained. For WIDER, validation precedes training, then unlabelled test;
for IMSFD, original training precedes original testing. Duplicate bytes with
conflicting identity labels or tasks are excluded entirely. Decode failures
are excluded. Every exclusion is recorded, and excluded originals are listed in the pending cleanup plan.
No perceptual deduplication was performed; identity-disjoint splits prevent
same-person leakage between the three recognition splits, assuming correct
source identity labels. Near-duplicate gallery/probe images remain possible.

WIDER's split assignments are preserved for retained files. Invalid/nonpositive
boxes are removed; valid boxes are clipped to image bounds and collapsed boxes
are removed. Difficulty attributes remain in metadata/wider_original. Empty
label files can result when no valid boxes remain. Inspect those examples
before choosing a training policy for ignored/unlabelled faces. Test has no
fabricated labels and is intentionally omitted from data.yaml evaluation.

Both main camera videos are grouped into multicam_session_001. They are not
assigned randomly to different splits. Synchronization, identity matches and
gate-event ground truth are unverified; annotation is needed before evaluation.
Generated output videos and prediction CSVs are deliberately not training data.
Active pipeline code and weights are in cam_video; project references are in docs.

REPRODUCIBILITY AND VERIFICATION
Code/prepare_dataset.py documents how this directory was built from original files.
Code/validate_dataset.py verifies destination image/video hashes, box ranges,
manifest counts, identity separation and gallery/probe availability.
The temporary inspection cache is listed for removal after successful validation.
The preparation script is retained for provenance; after cleanup, rebuilding requires restoring
the original source datasets at the historical paths recorded in manifests.
A completed build refuses overwrite.
summary.json contains actual counts after exclusions; validation.json contains
checks performed. If moving this folder, update the path in detection/data.yaml.

Next step: use the cleaned manifests to establish model baselines and label a
short camera session. Dataset preparation alone does not establish accuracy.
