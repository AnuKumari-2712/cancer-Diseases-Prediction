const mongoose = require('mongoose');

// Stores prediction metadata and private storage keys (no raw image blobs in MongoDB)
const predictionSchema = new mongoose.Schema(
  {
    userId: {
      type: mongoose.Schema.Types.ObjectId,
      ref: 'User',
      required: true,
      index: true,
    },
    originalFilename: {
      type: String,
      required: true,
      trim: true,
    },
    imageRef: {
      type: String,
      required: true,
    },
    gradcamRef: {
      type: String,
      default: null,
    },
    heatmapRef: {
      type: String,
      default: null,
    },
    predictedClass: {
      type: String,
      enum: ['Benign', 'Malignant'],
      required: true,
    },
    isMalignant: {
      type: Boolean,
      required: true,
    },
    confidence: {
      type: Number,
      required: true,
      min: 0,
      max: 1,
    },
    malignantProbability: {
      type: Number,
      required: true,
      min: 0,
      max: 1,
    },
    benignProbability: {
      type: Number,
      required: true,
      min: 0,
      max: 1,
    },
    threshold: {
      type: Number,
      required: true,
      min: 0,
      max: 1,
    },
    riskLevel: {
      type: String,
      default: '',
    },
    dimensions: {
      type: String,
      default: '',
    },
    modelVersion: {
      type: String,
      required: true,
    },
  },
  {
    timestamps: { createdAt: 'createdAt', updatedAt: 'updatedAt' },
  }
);

module.exports = mongoose.model('Prediction', predictionSchema);
