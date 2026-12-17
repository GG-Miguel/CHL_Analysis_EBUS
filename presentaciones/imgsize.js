const fs = require("fs");
// PNG width/height from the IHDR chunk
function imageSize(p) {
  const b = fs.readFileSync(p);
  if (b.toString("ascii", 1, 4) !== "PNG") throw new Error("not a PNG: " + p);
  return { width: b.readUInt32BE(16), height: b.readUInt32BE(20) };
}
module.exports = { imageSize };
