const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const http = require('node:http');
const request = require('supertest');
const mongoose = require('mongoose');

process.env.JWT_SECRET = process.env.JWT_SECRET || 'test-jwt-secret-key-12345';
process.env.UPLOAD_DIR = path.join(__dirname, '..', 'test_storage');

const { createApp } = require('../src/app');
const User = require('../src/models/User');
const Prediction = require('../src/models/Prediction');
const mlClient = require('../src/services/mlClient');

let app;
let mongoAvailable = false;

async function setup() {
  app = createApp();
  const uri = process.env.TEST_MONGO_URI || 'mongodb://127.0.0.1:27017/histopathai_test';
  try {
    await mongoose.connect(uri, { serverSelectionTimeoutMS: 2000 });
    mongoAvailable = true;
    await User.deleteMany({});
    await Prediction.deleteMany({});
  } catch (_) {
    mongoAvailable = false;
  }
}

async function teardown() {
  if (mongoAvailable) {
    await User.deleteMany({});
    await Prediction.deleteMany({});
    await mongoose.disconnect();
  }
  if (fs.existsSync(process.env.UPLOAD_DIR)) {
    fs.rmSync(process.env.UPLOAD_DIR, { recursive: true, force: true });
  }
}

test('Node.js Backend API Suite', async (t) => {
  await setup();
  t.after(teardown);

  await t.test('GET /api/health returns 200', async () => {
    const res = await request(app).get('/api/health');
    assert.equal(res.status, 200);
    assert.equal(res.body.status, 'ok');
  });

  await t.test('Protected route rejects missing Bearer token with 401', async () => {
    const res = await request(app).get('/api/auth/profile');
    assert.equal(res.status, 401);
  });

  await t.test('Auth & Prediction Ownership Flow (MongoDB + Node->FastAPI)', async (st) => {
    if (!mongoAvailable) {
      st.skip('Local MongoDB not running on 127.0.0.1:27017; set TEST_MONGO_URI to run DB tests.');
      return;
    }

    // 1. Register User A
    const regA = await request(app).post('/api/auth/register').send({
      name: 'Dr. Alice',
      email: 'alice@example.com',
      password: 'password123',
    });
    assert.equal(regA.status, 201);
    assert.ok(regA.body.token);
    const tokenA = regA.body.token;

    // Duplicate email rejected
    const regDup = await request(app).post('/api/auth/register').send({
      name: 'Dr. Alice 2',
      email: 'alice@example.com',
      password: 'password123',
    });
    assert.equal(regDup.status, 409);

    // 2. Login User A
    const loginA = await request(app).post('/api/auth/login').send({
      email: 'alice@example.com',
      password: 'password123',
    });
    assert.equal(loginA.status, 200);
    assert.ok(loginA.body.token);

    // 3. Profile with token
    const profA = await request(app)
      .get('/api/auth/profile')
      .set('Authorization', `Bearer ${tokenA}`);
    assert.equal(profA.status, 200);
    assert.equal(profA.body.user.email, 'alice@example.com');

    // 4. Register User B for ownership test
    const regB = await request(app).post('/api/auth/register').send({
      name: 'Dr. Bob',
      email: 'bob@example.com',
      password: 'password123',
    });
    assert.equal(regB.status, 201);
    const tokenB = regB.body.token;

    // 5. Mock FastAPI HTTP server or stub mlClient.predictSlide if FastAPI isn't live
    const origPredict = mlClient.predictSlide;
    const tinyPng = Buffer.from(
      'iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAYAAAAf8/9hAAAAEklEQVR42mNk+M9Qz0AEYBxVSFMAAP//AwAA//8AAP//AwAA',
      'base64'
    );
    mlClient.predictSlide = async () => ({
      predicted_class: 'Benign',
      is_malignant: false,
      confidence: 0.91,
      malignant_probability: 0.09,
      benign_probability: 0.91,
      threshold_used: 0.8,
      risk_level: 'Low Probability of Malignancy (Likely Benign)',
      original_dimensions: '16 x 16',
      model_version: 'ImprovedHistoCNN_v2_Scratch',
      gradcam_available: true,
      gradcam_overlay_b64: tinyPng.toString('base64'),
      gradcam_heatmap_b64: tinyPng.toString('base64'),
      calibration_note: 'Raw sigmoid score',
      disclaimer: 'FOR RESEARCH & EDUCATIONAL USE ONLY.',
    });

    try {
      const predRes = await request(app)
        .post('/api/predictions')
        .set('Authorization', `Bearer ${tokenA}`)
        .attach('image', tinyPng, 'sample.png');

      assert.equal(predRes.status, 201);
      const predId = predRes.body.prediction._id;
      assert.equal(predRes.body.prediction.predictedClass, 'Benign');

      // User A sees it in history
      const histA = await request(app)
        .get('/api/predictions/history')
        .set('Authorization', `Bearer ${tokenA}`);
      assert.equal(histA.status, 200);
      assert.equal(histA.body.predictions.length, 1);

      // User B CANNOT access User A's prediction
      const getByB = await request(app)
        .get(`/api/predictions/${predId}`)
        .set('Authorization', `Bearer ${tokenB}`);
      assert.equal(getByB.status, 404);

      // User B CANNOT delete User A's prediction
      const delByB = await request(app)
        .delete(`/api/predictions/${predId}`)
        .set('Authorization', `Bearer ${tokenB}`);
      assert.equal(delByB.status, 404);

      // Dashboard stats for User A
      const statsA = await request(app)
        .get('/api/dashboard/stats')
        .set('Authorization', `Bearer ${tokenA}`);
      assert.equal(statsA.status, 200);
      assert.equal(statsA.body.stats.totalPredictions, 1);
      assert.equal(statsA.body.stats.benignCount, 1);

      // User A deletes their own prediction
      const delByA = await request(app)
        .delete(`/api/predictions/${predId}`)
        .set('Authorization', `Bearer ${tokenA}`);
      assert.equal(delByA.status, 200);
    } finally {
      mlClient.predictSlide = origPredict;
    }
  });
});
