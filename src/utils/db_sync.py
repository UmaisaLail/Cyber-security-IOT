import pymongo
import os
from src.preprocessing.graph_builder import build_swat_graph

def sync_topology_to_db():
    # 1. Connect to MongoDB (Cloud or Local)
    mongo_uri = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
    try:
        client = pymongo.MongoClient(mongo_uri, serverSelectionTimeoutMS=5000)
        client.server_info()  # Force connection check
        print(f"✅ Step 1: MongoDB Connection Successful ({'Cloud' if 'mongodb+srv' in mongo_uri else 'Local'})")
    except Exception as e:
        print(f"❌ Step 1 FAILED: Connection Error - {e}")
        return False
    
    db = client["swat_security"]
    collection = db["topology"]

    # 2. Get the Edge Index from your build_swat_graph function
    edge_index = build_swat_graph()
    
    # FIX: Explicitly cast torch.int64 to native Python int (BSON compatibility)
    edges = edge_index.t().tolist()
    
    # 3. Format for MongoDB (Nodes and Edges)
    # Ensure all values are native Python types, not torch tensors
    try:
        topology_data = {
            "project": "industrial-security-gnn-rl",
            "nodes": [{"id": int(i), "label": f"Sensor_{i}"} for i in range(51)],
            "links": [{"source": int(edge[0]), "target": int(edge[1])} for edge in edges]
        }
        print(f"✅ Step 2: Serialization Successful - {len(topology_data['nodes'])} nodes, {len(topology_data['links'])} links")
    except Exception as e:
        print(f"❌ Step 2 FAILED: Serialization Error - {e}")
        return False

    # 4. Upsert (Update if exists, insert if not)
    try:
        result = collection.update_one(
            {"project": "industrial-security-gnn-rl"},
            {"$set": topology_data},
            upsert=True
        )
        print(f"✅ Step 3: Write Successful - Modified: {result.modified_count}, Upserted: {result.upserted_id is not None}")
    except Exception as e:
        print(f"❌ Step 3 FAILED: Write Permission Error - {e}")
        return False

    # 5. VERIFICATION: Query immediately to confirm document exists
    try:
        saved_doc = collection.find_one({"project": "industrial-security-gnn-rl"})
        if saved_doc is None:
            print("❌ Verification FAILED: Document not found after write")
            return False
        
        nodes_count = len(saved_doc.get("nodes", []))
        links_count = len(saved_doc.get("links", []))
        
        if nodes_count != 51:
            print(f"❌ Verification FAILED: Expected 51 nodes, got {nodes_count}")
            return False
        
        if links_count == 0:
            print(f"❌ Verification FAILED: Links array is empty")
            return False
            
        print(f"✅ Verification PASSED: {nodes_count} nodes, {links_count} links confirmed in DB")
        return True
        
    except Exception as e:
        print(f"❌ Verification FAILED: Query Error - {e}")
        return False

if __name__ == "__main__":
    success = sync_topology_to_db()
    if success:
        print("\n🎉 Topology sync complete! API endpoint should now return valid data.")
    else:
        print("\n⚠️ Sync failed. Check the step that failed above.")
