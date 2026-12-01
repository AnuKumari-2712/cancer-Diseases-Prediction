const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const express = require('express');
const Prediction = require('../models/Prediction');
const { requireAuth } = require('../middleware/auth');
const { upload } = require('../middleware/upload');
const mlClient = require('../services/mlClient');

const router = express.Router();

function getStorageDir() {
  const dir = path.resolve(process.env.UPLOAD_DIR || path.join(__dirname, '..', '..', 'storage'));
  if (!fs.existsSync(dir)) {
    fs.mkdirSync(dir, { recursive: true });
  }
  return dir;
}

function savePrivateBuffer(buffer, ext = '.png') {
  const filename = `${crypto.randomUUID()}${ext}`;
  const fullPath = path.join(getStorageDir(), filename);
  fs.writeFileSync(fullPath, buffer);
  return filename;
}

function removePrivateFile(filename) {
  if (!filename) return;
  const fullPath = path.join(getStorageDir(), path.basename(filename));
  if (fs.existsSync(fullPath)) {
    fs.unlinkSync(fullPath);
  }
}

router.post('/', requireAuth, upload.single('image'), async (req, res, next) => {
  try {
    if (!req.file) {
      return res.status(400).json({ error: 'Please upload a histopathology image file (field: image).' });
    }

    const thresholdRaw = req.body?.threshold;
    const threshold = thresholdRaw !== undefined && thresholdRaw !== '' ? Number(thresholdRaw) : undefined;
    if (threshold !== undefined && (Number.isNaN(threshold) || threshold < 0.05 || threshold > 0.95)) {
      return res.status(400).json({ error: 'Threshold must be a number between 0.05 and 0.95.' });
    }

    const mlResult = await mlClient.predictSlide({
      buffer: req.file.buffer,
      filename: req.file.originalname,
      mimetype: req.file.mimetype,
      threshold,
      includeGradcam: true,
    });

    const origExt = path.extname(req.file.originalname || '.png').toLowerCase() || '.png';
    const imageRef = savePrivateBuffer(req.file.buffer, origExt);

    let gradcamRef = null;
    let heatmapRef = null;
    if (mlResult.gradcam_available && mlResult.gradcam_overlay_b64) {
      gradcamRef = savePrivateBuffer(Buffer.from(mlResult.gradcam_overlay_b64, 'base64'), '.png');
    }
    if (mlResult.gradcam_available && mlResult.gradcam_heatmap_b64) {
      heatmapRef = savePrivateBuffer(Buffer.from(mlResult.gradcam_heatmap_b64, 'base64'), '.png');
    }

    const record = await Prediction.create({
      userId: req.user._id,
      originalFilename: req.file.originalname,
      imageRef,
      gradcamRef,
      heatmapRef,
      predictedClass: mlResult.predicted_class,
      isMalignant: mlResult.is_malignant,
      confidence: mlResult.confidence,
      malignantProbability: mlResult.malignant_probability,
      benignProbability: mlResult.benign_probability,
      threshold: mlResult.threshold_used,
      riskLevel: mlResult.risk_level || '',
      dimensions: mlResult.original_dimensions || '',
      modelVersion: mlResult.model_version,
    });

    res.status(201).json({
      prediction: record,
      gradcamOverlayBase64: mlResult.gradcam_overlay_b64 || null,
      gradcamHeatmapBase64: mlResult.gradcam_heatmap_b64 || null,
      calibrationNote: mlResult.calibration_note,
      disclaimer: mlResult.disclaimer,
    });
  } catch (err) {
    next(err);
  }
});

router.get('/history', requireAuth, async (req, res, next) => {
  try {
    const limit = Math.min(100, Math.max(1, Number(req.query.limit) || 50));
    const items = await Prediction.find({ userId: req.user._id })
      .sort({ createdAt: -1 })
      .limit(limit);
    res.json({ predictions: items });
  } catch (err) {
    next(err);
  }
});

router.get('/:id', requireAuth, async (req, res, next) => {
  try {
    const item = await Prediction.findOne({ _id: req.params.id, userId: req.user._id });
    if (!item) {
      return res.status(404).json({ error: 'Prediction record not found.' });
    }
    res.json({ prediction: item });
  } catch (err) {
    next(err);
  }
});

// Owner-only private image endpoint (original, overlay, heatmap)
router.get('/:id/image/:type', requireAuth, async (req, res, next) => {
  try {
    const item = await Prediction.findOne({ _id: req.params.id, userId: req.user._id });
    if (!item) {
      return res.status(404).json({ error: 'Prediction record not found.' });
    }

    const type = req.params.type;
    let ref = null;
    if (type === 'original') ref = item.imageRef;
    else if (type === 'overlay') ref = item.gradcamRef;
    else if (type === 'heatmap') ref = item.heatmapRef;
    else return res.status(400).json({ error: 'Invalid image type. Use original, overlay, or heatmap.' });

    if (!ref) {
      return res.status(404).json({ error: 'Requested image artifact is not available.' });
    }

    const fullPath = path.join(getStorageDir(), path.basename(ref));
    if (!fs.existsSync(fullPath)) {
      return res.status(404).json({ error: 'Stored image file not found on disk.' });
    }

    res.sendFile(fullPath);
  } catch (err) {
    next(err);
  }
});

router.delete('/:id', requireAuth, async (req, res, next) => {
  try {
    const item = await Prediction.findOneAndDelete({ _id: req.params.id, userId: req.user._id });
    if (!item) {
      return res.status(404).json({ error: 'Prediction record not found.' });
    }

    removePrivateFile(item.imageRef);
    removePrivateFile(item.gradcamRef);
    removePrivateFile(item.heatmapRef);

    res.json({ message: 'Prediction deleted.', id: item._id.toString() });
  } catch (err) {
    next(err);
  }
});

module.exports = router;
