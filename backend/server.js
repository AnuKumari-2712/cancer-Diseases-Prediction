require('dotenv').config();
const { connectDB } = require('./src/config/db');
const { createApp } = require('./src/app');

const PORT = Number(process.env.PORT) || 5000;
const MONGO_URI = process.env.MONGO_URI || 'mongodb://127.0.0.1:27017/histopathai';

if (!process.env.JWT_SECRET) {
  console.error('FATAL: JWT_SECRET environment variable is required.');
  process.exit(1);
}

async function start() {
  try {
    await connectDB(MONGO_URI);
    console.log('[Backend] Connected to MongoDB');
    const app = createApp();
    app.listen(PORT, () => {
      console.log(`[Backend] Express API listening on http://localhost:${PORT}`);
    });
  } catch (err) {
    console.error('[Backend] Startup failed:', err.message);
    process.exit(1);
  }
}

start();
