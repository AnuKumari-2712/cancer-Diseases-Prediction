const path = require('path');
const multer = require('multer');

const ALLOWED_EXTS = new Set(['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff']);
const MAX_FILE_SIZE = 10 * 1024 * 1024; // 10 MB

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: MAX_FILE_SIZE },
  fileFilter: (req, file, cb) => {
    const ext = path.extname(file.originalname || '').toLowerCase();
    if (!ALLOWED_EXTS.has(ext)) {
      const err = new Error(`Unsupported file format '${ext}'. Allowed: PNG, JPG, JPEG, BMP, TIF, TIFF.`);
      err.statusCode = 400;
      return cb(err);
    }
    cb(null, true);
  },
});

module.exports = { upload, ALLOWED_EXTS, MAX_FILE_SIZE };
