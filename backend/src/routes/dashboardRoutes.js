const express = require('express');
const Prediction = require('../models/Prediction');
const { requireAuth } = require('../middleware/auth');
const mlClient = require('../services/mlClient');

const router = express.Router();

router.get('/stats', requireAuth, async (req, res, next) => {
  try {
    const userId = req.user._id;
    const [total, malignantCount, benignCount, recent, agg] = await Promise.all([
      Prediction.countDocuments({ userId }),
      Prediction.countDocuments({ userId, predictedClass: 'Malignant' }),
      Prediction.countDocuments({ userId, predictedClass: 'Benign' }),
      Prediction.find({ userId }).sort({ createdAt: -1 }).limit(5),
      Prediction.aggregate([
        { $match: { userId } },
        { $group: { _id: null, avgConfidence: { $avg: '$confidence' } } },
      ]),
    ]);

    let mlHealth = { status: 'unreachable', model_loaded: false };
    try {
      mlHealth = await mlClient.getHealth();
    } catch (_) {
      // Keep dashboard usable even if ML service is temporarily offline
    }

    res.json({
      stats: {
        totalPredictions: total,
        malignantCount,
        benignCount,
        avgConfidence: agg[0]?.avgConfidence ? Number(agg[0].avgConfidence.toFixed(4)) : 0,
      },
      recentPredictions: recent,
      mlService: mlHealth,
    });
  } catch (err) {
    next(err);
  }
});

router.get('/model-info', async (req, res, next) => {
  try {
    const info = await mlClient.getModelInfo();
    res.json(info);
  } catch (err) {
    err.statusCode = 503;
    next(err);
  }
});

router.get('/ml-analytics', async (req, res, next) => {
  try {
    const analytics = await mlClient.getAnalytics();
    res.json(analytics);
  } catch (err) {
    err.statusCode = 503;
    next(err);
  }
});

router.get('/samples', requireAuth, async (req, res, next) => {
  try {
    const data = await mlClient.getSamples();
    res.json(data);
  } catch (err) {
    err.statusCode = 503;
    next(err);
  }
});

router.get('/samples/:category/:filename', requireAuth, async (req, res, next) => {
  try {
    const { category, filename } = req.params;
    const buf = await mlClient.getSampleImage(category, filename);
    res.setHeader('Content-Type', 'image/png');
    res.send(buf);
  } catch (err) {
    err.statusCode = err.response?.status || 503;
    next(err);
  }
});

module.exports = router;
