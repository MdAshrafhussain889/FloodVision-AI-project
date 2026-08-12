# FloodVision AI — Project Report

**FloodVision AI** is a research project that uses artificial intelligence to help rescue teams find flood victims faster. This report explains, in plain language, what the project does, how it works, what it achieves, and where it falls short.

---

# 1. Abstract

FloodVision AI is a computer system that looks at a single photo of a flood scene and answers three questions: Is there a flood in this photo? Where is the water? Where are the people, and who among them is in the most danger?

The system uses four separate AI models, each with one job. The first model checks whether the photo shows a flood at all. If it does, a second model draws an outline around every area of water. A third model finds every person in the photo. A fourth model then judges, for each person, how likely they are to be a victim. Finally, a scoring formula turns all of this information into one number between 0 and 100, which ranks each person as critical, high, medium, or low priority for rescue.

The models were trained on four real-world datasets of flood images, from satellites, drones, and ground-level cameras. In testing, the flood-detection model is the strongest part of the system, with an F1 score of about 0.97 (a combined measure of accuracy and completeness, explained later). The water-outline model is weaker, scoring about 0.45 on a common measure called IoU. The person-finding model achieves a respectable 0.839 on its key metric. The fourth model — the one that decides who is a victim — has never been properly tested, because its training and evaluation programs were never finished.

The system is a research prototype, not a certified tool for real rescue work. Its own documentation states that all outputs need a human to check them.

# 2. Introduction & Motivation

## The Problem: Rescue Teams Are Overwhelmed

When a flood strikes, the damage is spread over a huge area, and the danger to people is measured in hours, not days. Water rises quickly, buildings collapse, and people end up stranded on rooftops, in trees, or clinging to debris. Every minute of delay can cost a life.

To find these people, rescue teams rely on imagery from many sources. Drones fly over flooded neighborhoods. Helicopters and planes take photos from the air. Satellites capture wide views from space. Volunteers on the ground send photos taken from their phones. In a large flood event, this can mean thousands of photos in a single day.

Today, most of this work is done by human eyes. Teams of analysts sit in front of screens and look at photo after photo, searching for signs of people. This manual process has serious problems:

**It is slow.** A person can only look at a few hundred photos per hour before fatigue sets in. When the flood is covering a whole city, the backlog grows faster than the analysts can clear it.

**It is tiring.** Searching for small figures in dark, water-covered images is mentally exhausting. Attention drops, and things get missed. Studies of similar screening tasks — like reviewing security camera footage — show that people miss a significant fraction of events after long shifts.

**It is uneven.** Two analysts looking at the same photo may disagree about whether a person is in danger. There is no consistent standard for what makes someone a "critical" case.

**It is wasteful.** Most photos in a flood event show no people at all — just water and buildings. Analysts spend most of their time confirming that there is nothing to see.

## What Rescue Teams Currently Do

A typical rescue operation works like this. Incoming imagery is triaged: someone decides which photos might contain people and which can be ignored. Photos that look promising are examined closely. If a person is spotted, their location is marked, and a rescue crew is dispatched. Crews are limited — often only a handful of boats or helicopters — so the dispatcher has to decide which person to go to first. That decision is usually based on gut feeling: how deep the water looks, how many people are visible, how close the crew is.

The weakness of this approach is that the triage step — deciding which photos deserve a close look — is exactly where attention fails. A photo of a small person in a flooded street, in a batch of two hundred similar photos, is easy to miss. The person might be found hours later, or not at all.

## How This Project Is Different

FloodVision AI does not try to replace rescue crews. It tries to do the tiring, repetitive part of the job — looking at every photo, every time, without getting tired — and to make the triage decision consistent and explainable.

The system's core idea is a **pipeline**: a series of steps that a photo passes through, like an assembly line. Each step is handled by a different AI model, and each model does one simple job. The first model sorts the photos, keeping only the ones that show a flood. The second marks the water. The third finds the people. The fourth judges who is in danger. At the end, a scoring formula produces a ranked list: person A first, person B second, and so on, with the reasons for each ranking shown next to it.

This design has three advantages over a single big model. First, each model is specialized and can be trained on data matched to its task. Second, the pipeline is transparent: a responder can see exactly which step produced which result, instead of trusting a black box. Third, the ranked list gives rescue dispatchers something they did not have before — a consistent, auditable order of operations, computed the same way for every photo.

To see how this plays out in practice, imagine a dispatcher in an operations room during a flood. Photos stream in from a drone operator. The system quietly processes each one. On the big screen, the dispatcher sees a list that reads: "Person on rooftop of the blue-roofed house, east side — 81 points, critical." Next to it are the five contributing factors, each with its value, so anyone can see why that person ranked first. The dispatcher sends the nearest boat there first, then moves down the list. Without the system, that first person might have been found by luck — a tired analyst noticing a dot on a roof in photo 214 of 600.

## Who This Report Is For

This report is written for someone who wants to understand the project well enough to judge it — a project guide, a reviewer, or a technically interested reader. It is not a manual for running the system and it is not a defense of the project's choices; it is an honest description of what was built, what was found, and what is missing.

The report is organized around four questions. What is the problem? (Sections 1–2.) What data and methods were used? (Sections 3–4.) What were the results, and what do they mean? (Section 5.) And how complete is the project — what are its limits, and what should happen next? (Sections 6–9.) Where the project's own documentation contains gaps or warnings, they are reported as-is rather than smoothed over; the Limitations section in particular is worth reading in full before judging the project.

None of this is a finished product. The project's own documentation is honest about the gaps: one of the four models is untested, some data was incomplete, and the system is not certified for real operations. But the architecture — four simple models, one transparent scoring formula — is the kind of foundation that a real flood-response tool could be built on.

# 3. Datasets Used

AI models learn from examples. The quality of the examples determines the quality of the model. This project uses four main datasets, one or more for each model, and registers five more that are present or planned but not actually used. The table below summarizes the four active datasets; the sections that follow describe each one in detail.

| Dataset | What it contains | Size | Used to train |
|---------|------------------|:----:|---------------|
| MEDIC | Flood / non-flood photos (256×256) | 70,714 images | Flood classifier |
| FloodNet | Drone photos with water outlines | 2,343 images | Water segmenter, victim labels |
| Sen1Floods11 | Satellite radar images with water outlines | 446 chips downloaded | Water segmenter |
| Monpara | Ground-level photos of people in floods | 501 images, 2,072 people | Person detector |

A note on how data moves through the project. Every dataset is downloaded (or partially downloaded, as we will see) into a raw-data directory, then processed into a form the training programs can read, and finally split into training, validation, and test groups. The splits matter: models are graded on the test group, which no training decision may touch. The project keeps a data registry — a plain-text list of every dataset with its status — which is how we know that five more datasets were registered but never used. The registry itself is honest: entries are marked "present but unused" or "registered but no data" rather than silently omitted. That honesty is one of the project's better qualities, and it shows up again in the Limitations section.

## MEDIC — Training the Flood Detector

MEDIC is a collection of social-media-style flood photos gathered by crisis-computing researchers at the Qatar Computing Research Institute. Each image is small — 256 by 256 pixels — and is labeled either "flood" or "non-flood". A pixel is a single dot of color in an image; a 256×256 image has about 65,000 of them, which is low enough resolution that the images are quick to process.

The full published dataset has about 11,500 images. This project uses a larger version with label files listing 71,198 images, of which 70,714 actually exist on disk (484 are listed but missing — a minor data gap, about 0.7%). The images were split into three groups: training, validation, and test. The training group is what the model learns from. The validation group is used to check progress during training and decide when to stop. The test group is held back until the very end, so the final score reflects how the model behaves on images it has never seen.

MEDIC has one notable weakness: it is imbalanced. For every flood photo, there are roughly 12.3 non-flood photos. If a model is trained carelessly on such data, it can "cheat" by always answering "non-flood" and still be right most of the time. The project counters this with a technique called **focal loss** — a special way of calculating training errors that focuses the model's attention on the rare flood images and on the mistakes it finds hardest (explained further in the Methodology section).

MEDIC was chosen for the flood classifier for one simple reason: it is the largest dataset, and the first model in the pipeline needs to be the most reliable, since every later step depends on its decision.

## FloodNet — Training the Water Segmenter

FloodNet is a set of 2,343 photos taken by drones flying over flooded areas, collected by researchers at Johns Hopkins University. Unlike MEDIC's small social-media images, FloodNet photos are detailed aerial views: streets, houses, parks, rivers, and fields, seen from above, often partially covered with water.

Each FloodNet photo comes with a **mask** — a second image, the same size as the photo, where every pixel is marked as "water" or "not water". Masks are how a segmentation model learns: the model sees the photo, predicts where the water is, and compares its prediction to the mask. The comparison is scored with a measure called **IoU** (Intersection over Union), which is explained fully in the Results section.

FloodNet has a quirk that matters for training: 89.5% of its masks contain no water at all. Many drone photos show flooded streets or storm damage with no open water visible. The training program handles this by discarding those empty masks, keeping only the roughly 1,800 photos that actually show water.

FloodNet was chosen for the water segmenter because it matches the system's target use case: aerial views of floods, which is exactly what rescue drones produce. Its test photos are also used as the official evaluation set for the segmenter.

## Sen1Floods11 — Adding Radar Vision to the Segmenter

Sen1Floods11 is a satellite dataset published by a team of researchers (the name comes from the Sentinel-1 satellite and the 11 flood events covered). What makes it special is the sensor: **SAR** (Synthetic Aperture Radar). Radar sends radio waves down to the ground and measures how they bounce back. Radar can "see" through clouds, at night, and in heavy rain — conditions where ordinary cameras are blind. That makes SAR invaluable for floods, which often come with storm clouds.

The full published dataset has 4,461 image chips, each paired with a hand-drawn water mask. This project downloaded only 446 of them — about 10% of the published set — because the download from Google Cloud Storage was never completed. This is an important limitation, discussed in the Limitations section: the water segmenter was meant to learn from thousands of radar images, but only had 302 (after the train/validation/test split) available for training.

The raw satellite files come as multi-band radar imagery, which needs conversion before a standard model can read it. The preprocessing program turns each chip into a three-channel RGB composite (the "RGB" format that normal images use, with red, green, and blue channels), combining the radar's two main polarization channels and their difference. It also binarizes the labels: a pixel is either water or not.

Why include radar at all, when FloodNet already provides aerial photos? Because the two views complement each other. FloodNet shows what water looks like from a drone; Sen1Floods11 shows what water looks like from space, through clouds. A segmenter that has seen both is more robust — in principle. In practice, the shortfall means this benefit was mostly unrealized.

## Monpara — Training the Person Detector

Monpara is a small dataset of 501 photos of people in flood situations, collected from Roboflow (a platform for sharing computer-vision datasets). The photos are ground-level views: a person standing in flooded water, wading through a street, or being carried by a rescuer. Each photo has bounding boxes around the people — rectangles drawn around each person, stored in the YOLO format (a standard text format that lists, for each box, the person's class and the box's position and size).

The dataset has 2,072 person boxes in total, split into 351 training images, 75 validation images, and 75 test images. Because the boxes were already in the right format, no preprocessing was needed — the detector training program reads them directly.

Monpara is small, and the project's own documentation flags this: the person detector would be more robust with more data. But for a first version, Monpara is the only openly available dataset that matches the task — people standing in flood water, photographed from the ground.

## Additional Datasets: Registered but Not Used

Five more datasets appear in the project's data registry but contribute nothing to training. AIFloodSense (470 ground-level flood photos with four-class labels) and WaterV2 (2,188 ground-level water photos with binary masks) are fully downloaded and preprocessed, yet no training program references them. WorldFloods, DeepFlood, and SeaDroneSee are registered but have no data at all — their downloads were never completed. The project's documentation describes these honestly as "present but unused" or "registered but no data", and the core pipeline does not depend on them.

# 4. Methodology

## The Pipeline at a Glance

![Architecture](arch.png)

The system is an assembly line with a gate. A photo enters at one end. The first model decides whether it shows a flood. If the answer is no, the pipeline stops — there is nothing to do. If the answer is yes, two models work in parallel: one outlines the water, the other finds the people. Each person is then examined by the fourth model, and finally the scoring formula ranks everyone. The diagram above shows the whole flow; the figure below shows the same idea as five simple stages.

![Stages](stages.png)

The gate is a deliberate design choice. The water-outline and person-finding models are the slowest parts of the system, and running them on every non-flood photo would waste most of the compute. The cost is that the gate is a single point of failure: if the first model is wrong, nothing else happens. The interface shows the gate's confidence score so an operator can spot uncertain cases.

Two consequences of the gate deserve emphasis, because they shape everything else in this report. First, all downstream results are conditional on the gate: every metric for the segmenter, detector, and victim classifier describes only photos that the gate let through. Second, the gate's decision threshold (flood if probability is 0.50 or more) is a blunt instrument — a photo of a muddy street after heavy rain, or of a swimming pool, can be scored 0.49 and silently dropped even though it contains water. The project chose to accept these edge losses in exchange for speed and simplicity, and the choice is documented; whether it is the right trade-off for rescue work is an open question that the project never tested.

## How a Neural Network "Learns" — A Quick Primer

All four models are **neural networks**: programs with millions of adjustable numbers, called weights, that are tuned by training. The training process works like practice. The model is shown a training example — say, a photo and its correct label — and makes a guess. The **loss function** measures how wrong the guess was. Then a small adjustment, guided by an algorithm called **gradient descent**, tweaks the weights to make the same mistake less likely next time. This is repeated over the whole training set many times. One full pass through all training images is called an **epoch**. Training runs for a fixed number of epochs (or until the model stops improving on the validation set — a rule called **early stopping**).

Three more terms appear throughout this section. A **pretrained** model is one that was already trained on a huge general-purpose dataset (like ImageNet, a collection of millions of everyday photos) before being fine-tuned on the project's data. Pretraining is a technique called **transfer learning**: the model starts with a general understanding of images — edges, textures, shapes — and only has to learn the flood-specific parts. A **threshold** is a cutoff: for example, "flood if the score is at least 0.50". A **checkpoint** is a saved copy of a model's weights after training.

## The Four Models at a Glance

| Model | What it does | Architecture | Key metric |
|-------|--------------|--------------|:----------:|
| Flood classifier | Decides if the photo shows a flood | EfficientNet-V2-S | F1 ~0.97 |
| Water segmenter | Draws a water outline around every pixel of water | UNet + EfficientNet-B4 | IoU ~0.45 |
| Person detector | Finds people and draws boxes around them | YOLO11m | mAP50 0.839 |
| Victim classifier | Judges whether each person is in danger | ResNet-18 | not reported |

## The Flood Classifier: "Is This Photo a Flood?"

The first model is a **binary classifier**: it looks at the whole image and answers one question — flood, or no flood? It uses an architecture called **EfficientNet-V2-S**, a well-known image-classification network designed partly by an automated search process and small enough to run quickly. The "S" stands for Small.

The classifier works in a simple way. It reads the photo as a grid of pixel values, runs them through a long sequence of layers that detect increasingly complex patterns — first edges, then textures, then shapes like roofs, trees, and water surfaces — and finally outputs two numbers: the probability that the photo shows a flood, and the probability that it does not. If the flood probability is 0.50 or more, the pipeline continues; otherwise it stops.

Training details worth knowing: the model was initialized with ImageNet-pretrained weights (transfer learning), then fine-tuned on the 70,714 MEDIC images using the **AdamW** optimizer at a learning rate of 1e-4, a batch size of 32, and a cosine learning-rate schedule over 50 epochs. (The **learning rate** is the size of the weight adjustments; the **batch size** is how many images are processed at once.) Because MEDIC is imbalanced 12.3:1, training used focal loss with alpha 0.25 and gamma 2.0 plus inverse-frequency class weights — both techniques that stop the model from ignoring the rare flood class. Early stopping watched validation F1 with patience 10, meaning training stopped if F1 did not improve for 10 epochs.

## The Water Segmenter: "Where Exactly Is the Water?"

The second model is a **segmenter**: it does not answer yes or no, but marks every pixel of the image as water or not water — effectively drawing a detailed outline around every flooded area. The output is a mask, the same size as the input, which the interface displays as a colored overlay on the photo.

The architecture is a **UNet with an EfficientNet-B4 encoder**. A UNet has two halves. The first half, the encoder, compresses the image into a compact summary of what it contains — the same kind of pattern-detection stack the classifier uses. The second half, the decoder, expands that summary back to full image size, reconstructing the mask. The two halves are connected by **skip connections**, which carry fine detail (like the exact edge of a rooftop) directly from the encoder to the decoder, so the output mask keeps sharp boundaries instead of becoming blurry. The "B4" is the size of the encoder backbone; larger backbones are more accurate and slower.

Training used two datasets at once: the 302 Sen1Floods11 radar chips and about 1,800 FloodNet drone photos, after discarding empty masks. The loss was a 50/50 combination of two loss functions — **Dice loss**, which measures overlap between predicted and true masks, and **binary cross-entropy**, which measures per-pixel agreement — so the model is pushed both to cover the water well and to classify each pixel correctly. Optimization used AdamW at 1e-4, batch size 8, cosine scheduling over 80 epochs, and early stopping on validation IoU with patience 15.

At inference time the model outputs a per-pixel water probability, and a threshold turns it into a final mask. The project deliberately uses a low threshold of 0.10. The reasoning is a safety trade-off: with a low threshold the model will overestimate water (false positives), but it will rarely miss real water (false negatives). For flood rescue, missing water is the more dangerous error — an underestimated water area could lead responders to assume a person is safe when they are actually surrounded by floodwater.

## The Person Detector: "Where Are the People?"

The third model is a **detector**: it finds every person in the photo and draws a bounding box around each one, along with a confidence score (a number from 0 to 1 saying how sure the model is). The detector is a **YOLO11m** model — YOLO, short for "You Only Look Once", is a family of detection architectures known for doing the whole job in a single pass over the image, which makes them fast. The "11" is the generation, and "m" the medium size.

Conceptually, YOLO divides the image into a grid and, in one forward pass, predicts for each grid cell whether a person's center falls there, and how big the surrounding box should be. Because the whole image is processed at once, YOLO is much faster than older detectors that had to scan many window positions.

Training used the 501 Monpara images with 2,072 person boxes, at 640×640 resolution, using the framework's built-in recipe: the CIoU and distribution-focal losses, the AdamW optimizer, and an aggressive augmentation pipeline — **mosaic** (stitching four photos into one composite), **mixup** (blending photos), and **copy-paste** (pasting people onto other backgrounds). These augmentations manufacture new training examples, which matters here because the dataset is small.

The detector's real-world output is visible in the figure below — a montage saved from an actual validation run, showing the model drawing boxes around people in flood photos.

![DetectorOutput](sample_detector_output.jpg)

## The Victim Classifier: "Who Is in Danger?"

The fourth model is another binary classifier, but its input is not a whole scene: it is a single cropped photo of one person, cut from the original image using the detector's bounding box. The model is a **ResNet-18**, a compact and well-established architecture suitable for small inputs (here 224×224). Its job is to estimate the probability that this particular person is a victim — that is, in danger and needing rescue — versus safe.

A critical caveat hangs over this model. Its training labels were not made by human annotators: a person crop was labeled "victim" if the segmenter's water mask overlapped the crop by more than a fixed amount. This creates a **circular dependency**: the victim classifier learns from the segmenter's output, so any error in the segmenter is baked into the victim classifier's labels. The victim classifier can never be more accurate than the segmenter that labeled its training data.

Worse, the project's repository is missing both the training program and the evaluation program for this model. The architecture is known (ResNet-18), and a checkpoint exists, but the hyperparameters, loss, and data splits used are unrecoverable. No performance metrics exist for it. This is the most serious gap in the project, and it is discussed again in the Results and Limitations sections.

## Risk Scoring: Turning Five Numbers into One Priority

The final step combines everything into one score. For each detected person, the system collects five numbers, each between 0 and 1:

| Factor | Weight | What it measures |
|--------|:------:|------------------|
| Victim probability | 0.30 | How likely the victim classifier thinks this person is in danger |
| Water overlap | 0.25 | What fraction of the person's box is covered by detected water |
| Detector confidence | 0.20 | How sure the person detector is about this box |
| Flood probability | 0.15 | How sure the flood classifier is that the scene is a flood |
| Person size | 0.10 | How large the person appears in the image (normalized box area) |

The score is a weighted sum: each factor is multiplied by its weight, and the five products are added. The result is scaled to a 0–100 range. The weights are deliberate design choices, not learned values. The reasoning is that victim probability is the most direct evidence of danger, water overlap is the second strongest signal, detector confidence and flood probability corroborate the scene, and person size is a minor secondary factor. Because the weights are fixed and visible, every score can be audited: a responder can see exactly why person A scored higher than person B, and can override the ranking if the evidence contradicts their own eyes.

The final score maps to a priority level: 80 or above is critical, 60–79 high, 40–59 medium, and below 40 low. Each level has an assigned color in the rescue table (dark red, red, amber, green).

| Score range | Priority | Color | What it tells the dispatcher |
|:-----------:|:--------:|-------|------------------------------|
| 80–100 | Critical | Dark red | Multiple strong signals point to imminent danger; go now |
| 60–79 | High | Red | Likely in danger; next after critical cases |
| 40–59 | Medium | Amber | Possibly at risk; verify with a closer look |
| 0–39 | Low | Green | Little evidence of danger; lowest priority |

Two observations about the thresholds. First, they are deliberately asymmetric: a score of 79 ("high") and 81 ("critical") are only two points apart, yet they change the dispatch order. That is an acceptable cost of simplicity — the alternatives, like fuzzy bands or continuous priorities, make the list harder to explain to crews. Second, the thresholds were chosen by judgment, not tuned against rescue outcomes. There is no data on how the mapping should be optimized, which is worth remembering whenever the list feels arbitrary.

**A worked example.** Imagine a photo of a flooded village street. The system finds a person standing chest-deep in water. The four models return these values: the victim classifier says 0.85, the water mask covers 90% of the person's box (0.90), the detector is 0.88 confident, the flood classifier is 0.97 sure it is a flood, and the person takes up about 12% of the frame (0.12). The score is:

0.30 × 0.85 + 0.25 × 0.90 + 0.20 × 0.88 + 0.15 × 0.97 + 0.10 × 0.12 = 0.255 + 0.225 + 0.176 + 0.1455 + 0.012 = 0.8135, which rounds to **81.4 — Critical priority**.

Now imagine a second person in the same photo, standing on a balcony well above the water: victim probability 0.20, water overlap 0.05, detector confidence 0.75, flood probability 0.97, person size 0.08. The score is 0.30×0.20 + 0.25×0.05 + 0.20×0.75 + 0.15×0.97 + 0.10×0.08 = 0.06 + 0.0125 + 0.15 + 0.1455 + 0.008 = 0.376, which rounds to **37.6 — Low priority**. The ranking logic is easy to follow, which is exactly the point of the design.

## How Each Model Was Evaluated

Each model was tested on data it had not seen during training. The classifier was tested on the MEDIC test set using F1 and AUC. The segmenter was tested on the FloodNet test set using IoU. The detector's number comes from the training program's own post-training validation on the Monpara validation set (the separate evaluation program is broken — see Limitations). The victim classifier was never evaluated. Cross-domain evaluations — testing a model on a different dataset than it trained on — were attempted for several combinations, but the programs print their results to the screen and never save them, so those results are lost. No comparisons against alternative model architectures were ever run.

# 5. Results

## The Numbers at a Glance

![MetricsChart](metrics_chart.png)

The chart above compares the four models' key metrics. Note that the bars are not directly comparable — each model uses the metric that suits its task — but the contrast is informative. The table below gives the same information in text form, with a plain-language interpretation of each number.

Reading the chart honestly requires three caveats. First, every bar comes from a different test set: the classifier was graded on MEDIC photos, the segmenter on FloodNet drone photos, and the detector on Monpara ground photos. Comparing bars across models compares the models *and* their test conditions at once. Second, three of the four bars come from the model's own training or validation pipeline, not from an independent evaluation program — and for the detector, the standalone evaluation program is known to load the wrong checkpoint (see Limitations). Third, the victim classifier has no bar at all, because no measurement exists; its absence is itself the most important fact in this chart.

| Model | Key metric | Value | What it means in practice |
|-------|-----------|:-----:|---------------------------|
| Flood classifier | F1 score | ~0.97 | Finds floods reliably; few missed or false flood alarms |
| Flood classifier | AUC | ~0.95 | Sorts flood photos above non-flood photos almost always |
| Water segmenter | IoU | ~0.45 | Water outline overlaps the truth only about half the time |
| Person detector | mAP50 | 0.839 | Finds most people; some boxes are misplaced or missed |
| Victim classifier | — | not reported | No evidence of whether victim judgments are right |

## Understanding the Metrics

The results section uses four technical measures, each of which deserves a plain explanation.

**F1 score** (flood classifier): precision and recall combined into one number. Precision asks: of all the photos the model called floods, how many really were floods? Recall asks: of all the real floods, how many did the model find? F1 is their harmonic average — it only reaches 1.0 if both are near-perfect.

**AUC** (flood classifier): the area under the ROC curve, a standard way to measure a classifier's ability to rank. An AUC of 0.95 means that if you pick one flood photo and one non-flood photo at random, the model ranks the flood photo higher 95% of the time.

**IoU** (water segmenter): Intersection over Union. Take the model's predicted water area and the true water area. Divide their overlap (the intersection) by the total area they cover together (the union). A perfect mask scores 1.0; no overlap at all scores 0.0. An IoU of 0.45 is moderate: the outline is in the right place, but noticeably imprecise.

**mAP50** (person detector): mean Average Precision at 50% overlap. For detection, a "correct" hit means the predicted box overlaps the true box by at least 50% of their union (that is the "50"). mAP averages precision across confidence levels. A value of 0.839 means the model finds most people, but roughly one in six detections is a miss or a poor box.

## Interpreting Each Result

**The flood classifier is the system's strongest component.** An F1 of about 0.97 means that when the model says "flood", it is almost always right, and it misses very few real floods. An AUC of 0.95 confirms that its ranking ability is strong. These numbers are especially good given the 12.3:1 imbalance in MEDIC. Two caveats: these results are only on MEDIC photos, so behavior on drone or satellite images is unknown; and the classifier's error rate, while small, matters enormously, because it is the gate — when it errs, the whole pipeline stops.

**The water segmenter is the weakest validated model.** An IoU of 0.45 on the FloodNet test set means the predicted water outline agrees with the true outline only about half the time. In practice, this is usable for triage — the outline shows where the water roughly is — but not precise enough for fine decisions such as whether a specific house is flooded. Two known causes weigh on this number. First, a mask-normalization defect was found after training (the masks were stored with pixel values 0 and 255 while the loss expected 0 and 1), and the 0.45 figure comes from a corrected re-run. Second, the segmenter was trained on only 302 radar chips instead of the intended several thousand, so its radar ability is untested. For a responder, the practical takeaway is: trust the flood classifier, treat the segmenter's outline as approximate, and never make a life-or-death decision on the outline alone.

**The person detector performs well for its data size.** An mAP50 of 0.839 on Monpara validation is respectable for 501 training images. YOLO's augmentation pipeline deserves much of the credit. The practical meaning: the system will find most people in photos like the ones it trained on, but will occasionally draw a wrong box or miss a person entirely — and it has never been tested on drone views of people, which is what a real operation would produce.

**The victim classifier has no results at all.** No evaluation program exists, and no metrics were recorded. This is not a small omission: the victim classifier's output carries the highest weight (0.30) in the risk score. The practical consequence is that the final priority rankings, while transparent in their arithmetic, rest on an untested model. The rest of the numbers in this report should be read with that in mind.

**What was not measured.** Cross-domain performance (a model trained on one dataset, tested on another) is unknown for every model. End-to-end accuracy — does the full pipeline, start to finish, produce correct priorities? — was never measured. Ranking quality against real rescue outcomes was never measured. The reported numbers are point estimates from single runs, with no confidence intervals and no baseline comparisons.

The end-to-end gap deserves one more sentence, because it is the question that matters most to a rescue team. Even if every component metric were excellent, the pipeline's value depends on the chain working as a whole: gate passes the right photos, segmenter and detector agree about where the water and the people are, the victim classifier makes sound judgments, and the scoring formula then ranks correctly. That chain was never tested as one system. The component numbers in this report are the best available evidence about the chain, and they are mixed evidence — a strong classifier, a weak segmenter, an untested victim model. Anyone who trusts the final ranking is trusting a chain whose weakest link has never been inspected.

# 6. Implementation Overview

## The Technology Stack

The system is written in Python. Deep learning runs on **PyTorch**, the open-source framework used for the classifier, segmenter, and victim classifier; the detector uses the **Ultralytics** library, which wraps the YOLO models. Supporting libraries handle the plumbing: TorchVision for model architectures and image transforms, Segmentation Models PyTorch for the UNet, Pillow for image reading and writing, NumPy for array math, Pandas for the rescue-priority tables, and Plotly for charts in the interface.

Two interfaces face the user. The primary one is a **Streamlit** web app: an operator uploads a photo, the pipeline runs, and the app displays the flood verdict, a colored water overlay, the person boxes, and the ranked rescue table. The secondary interface is a **FastAPI** REST service (an HTTP service that other programs can call), so the pipeline can be embedded in other tools. A third piece — a **React** browser frontend built with Vite and Tailwind CSS — compiles to a static website but is not served by any deployment configuration (see Limitations).

The two working interfaces are different in spirit. Streamlit is a human's tool: it walks one photo at a time through the pipeline and presents the evidence on screen. The REST service is a machine's tool: it accepts a request containing a photo and returns a structured answer — flood verdict, water mask, person boxes, victim probabilities, and the ranked list — that another program can act on. The pipeline logic behind both is the same code, which is the sensible way to build it; the split exists only so that a human and a computer can both talk to the system without getting in each other's way. What neither interface does is batch work: there is no "process this folder of 500 photos" mode, so a large event would still require an analyst to feed photos in one at a time.

The four model checkpoints total about 238 MB on disk. The programs detect hardware automatically and run on CPU or GPU.

## How It Is Deployed

Deployment is deliberately simple. The project expects model checkpoints in a models directory, data in raw and processed data directories, and dependencies installed from a requirements file. Typical use: install the dependencies, place the checkpoints, launch the interface, and upload photos. Model weights and datasets are excluded from version control, so checkpoints must be regenerated by training or copied in manually.

The project makes no attempt at operational hardening. There is no containerization (no Docker), no automated test suite, no CI/CD pipeline, and no experiment logging beyond screen output. This is consistent with its status as a research prototype: the goal was a working, inspectable pipeline, not a production service.

## A Walk Through the Interface

The Streamlit interface is where the pipeline becomes visible to a human, and walking through it shows how the pieces connect. The operator starts on an upload screen: choose a photo file, and the interface immediately runs the flood gate. If the photo is judged non-flood, the screen says so and stops — no water overlay, no boxes, no ranking. If the gate passes, the interface runs the segmenter and the detector, then the victim classifier on every detected person, then the scoring formula.

The results screen has four parts, roughly mirroring the pipeline. The verdict line states the flood probability and whether the photo passed the gate. Below it, the photo appears twice: once with the segmenter's water mask drawn as a translucent colored overlay, and once with the detector's boxes around people, each labeled with its confidence score. Underneath sits the rescue table: one row per person, with a thumbnail crop, the five contributing factor values, the weighted score, the priority level, and its color. Finally, a small summary line reports the photo's processing time.

That screen is the whole product. There is no map view, no photo archive, no multi-user workflow, no way to push priorities to field crews. The project's ambition stops at "here is the evidence and here is the ranking" — which is precisely why the design principle matters: everything the screen claims is traceable to a model output, and everything on screen can be checked by a human before any crew is dispatched.

# 7. Limitations

This section describes the project's five most important limitations and, for each one, what it means in practice for someone using the system.

**The segmenter was trained on a fraction of its intended data.** The Sen1Floods11 download from Google Cloud Storage was never completed: 446 of 4,461 published chips arrived, and only 302 were available for training after the data split — a 91.5% shortfall. Nothing in the training program checks how much data should be present; it simply trains on whatever it finds. The practical consequence: the water segmenter never really learned to see water through clouds from space, which was the entire point of including a radar dataset. The reported IoU of 0.45 was measured on drone photos, not radar, so the model's true radar ability remains unknown — and the honest expectation is that it is worse than the headline number suggests.

**A mask-normalization bug affected segmentation training.** The preprocessing program saved water masks with pixel values of 0 and 255, but the training program's loss function expects 0 and 1. A dividing step that fixes this exists in the image transforms, but the audit concluded the original training run almost certainly did not use it — meaning the model effectively trained with error signals 255 times larger than intended. The README's "(corrected)" label indicates a re-run with the fix. The practical consequence is that historical numbers are not comparable, and the current 0.45 should be read as "after the fix", not "the original result".

**The detector's evaluation program loads the wrong model.** The standalone program that evaluates the person detector points to the old v1 checkpoint (161 MB) instead of the current v2 (39 MB). Any evaluation run through that program measures the wrong model. The interface itself uses the correct v2 weights, so live inference is unaffected; but reported numbers must come from the training program's built-in validation, and the evaluation pipeline stays unreliable until the path is fixed.

**The victim classifier is entirely unvalidated.** The model with the highest weight in the risk score has no training program, no evaluation program, and no metrics in the repository. Its labels came from the segmenter's water masks (a circular dependency), so its errors are coupled to the segmenter's errors, and its training details are irrecoverable. The practical consequence is the most serious one in this report: the priority rankings produced by the system — the whole point of the project — rest on a model whose accuracy has never been measured. A user cannot know whether the victim judgments are 90% right or 50% right.

**The web frontend is not served in production.** The React frontend builds successfully, but no configuration serves it together with the backend API; it requires manual setup alongside the API, so in practice only the Streamlit interface is usable. Relatedly, configuration values such as thresholds are hardcoded in the programs rather than read from environment settings, and several inference paths lack defensive error handling. The practical consequence is limited model correctness impact but real deployment friction: standing up the system for a pilot would require manual configuration work.

## Which Limitation Matters Most

If a reviewer is looking for one sentence to remember, it is this: the system's final ranking — its only output — is driven by an untested model. The victim classifier carries the highest weight in the risk score, was never evaluated, and cannot even be retrained, because its training program is missing. Every other limitation either has a workaround or degrades gracefully; this one does not. The segmenter's data shortfall makes its outline approximate (usable for triage), the normalization bug was corrected in a re-run, the detector's evaluation path is bypassed in the interface, and the unserved frontend is an engineering inconvenience. But nothing in the project compensates for an unmeasured model that dominates the score. A reasonable judgment of this project, after reading this report, is: promising architecture, one excellent model, one good model, one mediocre model, one unknown model — and the unknown model is the one making the final call.

## Ethics and Responsible Use

A system that ranks people by danger touches on questions that go beyond engineering, and the project's own choices — deliberate or accidental — deserve a brief discussion. Three points stand out.

The first is the human-in-the-loop principle. The interface is designed to present evidence alongside rankings, not to issue orders, and the project's documentation explicitly states that all outputs require human verification. This is the right posture for a triage aid, and it is the only reason the system could be considered for any pilot at all. If the rankings were treated as final without review, the system would be irresponsible regardless of its metrics.

The second is the danger of silent confidence. The system displays a crisp number — 81.4, critical — next to a person's photo, and a crisp number invites trust. But as this report has shown, that number flows from an untested model, a gate that has never been tested on drone imagery, and thresholds chosen by judgment. A well-designed interface would not just show the number; it would show the evidence gaps next to it. The current interface shows the five factors but not their reliability.

The third is fairness and privacy. The detector and victim classifier were trained on a small, narrow set of photos — people wading through streets, mostly able-bodied adults — and their behavior on children, the elderly, or people in wheelchairs is unknown; rescue priorities that silently undervalue such groups would be a serious harm. And every photo processed is a photo of a real person in distress, which raises questions about retention, sharing, and consent that the project does not address at all. None of these concerns is fatal to the project, but none of them is answered either, and a guide reviewing it should ask how they would be handled in a real deployment.

# 8. Future Work

The project's own documentation ranks future work by priority. Four fixes are critical. First, correct the mask normalization so segmentation training runs on clean data. Second, point the detector's evaluation program at the correct checkpoint. Third, write a training program for the victim classifier, which currently cannot be reproduced. Fourth, break the circular dependency in victim labels — for example by having humans label a subset of person crops — so the victim classifier no longer inherits the segmenter's errors.

The next tier of work would turn the prototype into a credible system. Complete the Sen1Floods11 download and retrain the segmenter on the full radar dataset. Persist cross-domain evaluation results instead of printing them and losing them. Measure the victim classifier, add confidence intervals to all metrics, and run baseline comparisons against alternative architectures. Set fixed random seeds so training is reproducible, and add experiment logging.

On the data side, the biggest lever is more person-in-flood photos: the detector's 501 training images are the project's tightest data constraint, and synthetic data generation (creating realistic artificial flood photos) is a promising way to relax it. On the engineering side, containerization, automated tests, and a deployment script that serves the React frontend would move the system toward operational readiness.

One more item belongs on the list, and it is aimed at anyone evaluating this project rather than at the project itself: the claims in this report should be reproducible. Every metric quoted here came from a single run of a single program, with no recorded random seed and no saved logs. The natural next step — before any of the feature work above — is to re-run each training and evaluation exactly as documented, save the outputs, and confirm the numbers in this report. Reproducibility is the cheapest form of credibility a research prototype can buy, and this one has not bought it yet.

# 9. Conclusion

FloodVision AI is a working, inspectable pipeline that goes from a single flood photo to a ranked rescue list. The flood classifier is genuinely good (F1 ≈ 0.97), the person detector is respectable (mAP50 = 0.839), the water segmenter is usable though imprecise (IoU ≈ 0.45), and the risk-scoring design — five transparent factors, fixed weights, one auditable number — is a sound foundation.

But the project's own documentation is the most valuable thing about it. Every gap is recorded: the incomplete radar dataset, the normalization bug, the broken evaluation path, the unvalidated victim classifier, the unserved frontend. The highest-weighted factor in the risk score comes from the one model with no evidence behind it, and cross-domain behavior is untested across the board. The system is a research prototype, and its outputs require human verification.

With the critical fixes in the Future Work section — especially validating the victim classifier and retraining the segmenter on complete data — this pipeline could grow into a genuinely useful decision-support tool for flood rescue. As it stands, it is an honest, well-documented foundation: the right architecture, mostly the right data, and a clear list of what remains to be done.

A final word on how to judge this project. The temptation, when reading about the untested victim classifier and the incomplete datasets, is to write the project off. That would be too harsh — and, in its own way, too easy. What FloodVision AI actually demonstrates is that a small team can assemble a complete, explainable flood-victim triage pipeline from open datasets and open models, and that the hard part is not the assembly but the validation. Every component here exists, every component runs, and every component's weaknesses are documented in the project's own files. That is a rare and useful property in research software, and it is the reason this report recommends fixing and validating the pipeline rather than discarding it.

---

*End of Project Report*
