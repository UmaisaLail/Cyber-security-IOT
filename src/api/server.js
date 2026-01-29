const express = require('express');
const mongoose = require('mongoose');
const cors = require('cors');

const app = express();
app.use(cors());
app.use(express.json());

// 1. Connect to the MongoDB database your Python script is filling
mongoose.connect('mongodb://localhost:27017/swat_security')
    .then(() => console.log('✅ Connected to MongoDB Security Vault'))
    .catch(err => console.error('❌ DB Connection Error:', err));

// 2. Define the Schema (Must match the Python dictionary keys)
const LogSchema = new mongoose.Schema({
    timestamp: Date,
    simulation_step: Number,
    anomaly_score: Number,
    action: Number, 
    status: String,
    top_anomalous_sensors: [Number]
});

const Log = mongoose.model('security_logs', LogSchema);

// 3. The 'Alerts' Route: Fetches the last 20 events for the dashboard
app.get('/api/alerts', async (req, res) => {
    try {
        const logs = await Log.find().sort({ timestamp: -1 }).limit(20);
        res.json(logs);
    } catch (err) {
        res.status(500).json({ error: "Failed to fetch logs" });
    }
});

// 4. The 'Topology' Route: Sends the graph map we built in Python
app.get('/api/topology', async (req, res) => {
    const topology = await mongoose.connection.db.collection('topology').findOne({ project: "industrial-security-gnn-rl" });
    res.json(topology);
});

const PORT = 5000;
app.listen(PORT, () => console.log(`🚀 API is live on http://localhost:${PORT}`));