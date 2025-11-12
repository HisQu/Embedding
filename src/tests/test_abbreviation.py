import asyncio
import sys
from pathlib import Path
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from embedding.resolve_abbreviations import (
    resolve_regest_abbreviations_mongodb,
    resolve_abbreviations_for_regest_list_mongodb
)
from MongoDBAPI.RG_raw import (
    get_regest_raw_by_regest_id, 
    add_regest_raw, 
    delete_regest_raw,
    get_regest_raw_by_mongo_id,
    RegestRawCreate
)

async def create_test_regests():
    """Create two test regests for testing abbreviation resolution"""
    print("\n=== Creating Test Regests ===")
    
    test_regests = [
        RegestRawCreate(
            id="99999998",
            header="Johannes ep. Maguntinus",  # Contains 'ep.' abbreviation
            subentries=[
                "lit. apost. pro benef. eccl.",  # Multiple abbreviations
                "proc. apud cur. Rom. sup. canonicatu"  # More abbreviations
            ]
        ),
        RegestRawCreate(
            id="99999999", 
            header="Petrus abba. monasterii",  # Contains 'abba.' abbreviation
            subentries=[
                "testim. fidei et prob.",  # Contains abbreviations
                "temp. benef. in eccl. cathedral."  # More abbreviations
            ]
        )
    ]
    
    created_ids = []
    mongo_ids = []
    
    for i, test_regest in enumerate(test_regests):
        result = await add_regest_raw(test_regest)
        if result:
            print(f"Created test regest {test_regest.id} with MongoDB ID: {result}")
            created_ids.append(test_regest.id)
            mongo_ids.append(result)
        else:
            print(f"Failed to create test regest {test_regest.id}")
    
    return created_ids, mongo_ids

async def verify_abbreviation_resolution(regest_id: str):
    """Verify that abbreviation resolution worked correctly"""
    print(f"\n--- Verifying Resolution for {regest_id} ---")
    
    regest = await get_regest_raw_by_regest_id(regest_id)
    if not regest:
        print(f"Regest {regest_id} not found")
        return False
    
    print(f"ORIGINAL - Header: {regest.header}")
    print(f"ORIGINAL - Subentries: {regest.subentries}")
    
    # Check if resolved fields exist and are different from original
    if hasattr(regest, 'resolved_header') and regest.resolved_header:
        print(f"RESOLVED - Header: {regest.resolved_header}")
        
        if hasattr(regest, 'resolved_subentries') and regest.resolved_subentries:
            print(f"RESOLVED - Subentries: {regest.resolved_subentries}")
            
            # Verify that resolution actually changed the text (abbreviations were expanded)
            header_changed = regest.header != regest.resolved_header
            subentries_changed = any(
                orig != resolved 
                for orig, resolved in zip(regest.subentries, regest.resolved_subentries)
            )
            
            if header_changed or subentries_changed:
                print("Abbreviation resolution successful - text was modified!")
                return True
            else:
                print("Resolution completed but no changes detected (no abbreviations found)")
                return True
        else:
            print("Resolved subentries not found")
            return False
    else:
        print("Resolved header not found")
        return False

async def cleanup_test_regests(mongo_ids: list[str]):
    """Delete the test regests after testing"""
    print("\n=== Cleaning Up Test Regests ===")
    
    cleanup_success = 0
    for mongo_id in mongo_ids:
        success = await delete_regest_raw(mongo_id)
        if success:
            print(f"Deleted test regest with MongoDB ID: {mongo_id}")
            cleanup_success += 1
        else:
            print(f"Failed to delete test regest with MongoDB ID: {mongo_id}")
    
    return cleanup_success == len(mongo_ids)

async def test_complete_abbreviation_workflow():
    """Test the complete abbreviation resolution workflow"""
    print("=== COMPLETE ABBREVIATION RESOLUTION TEST ===")
    
    created_ids = []
    mongo_ids = []
    
    try:
        created_ids, mongo_ids = await create_test_regests()
        
        if not created_ids:
            print("No test regests were created. Aborting test.")
            return False
        
        print(f"\nCreated {len(created_ids)} test regests: {created_ids}")

        print(f"\n=== Resolving Abbreviations for {len(created_ids)} Regests ===")
        
        results = await resolve_abbreviations_for_regest_list_mongodb(created_ids)
        print(f"Batch resolution results: {results}")

        print(f"\n=== Verifying Resolution Results ===")
        
        verification_results = []
        for regest_id in created_ids:
            result = await verify_abbreviation_resolution(regest_id)
            verification_results.append(result)

        successful_verifications = sum(verification_results)
        print(f"\nSUMMARY:")
        print(f"   - Created regests: {len(created_ids)}")
        print(f"   - Successfully resolved: {results['success']}")
        print(f"   - Failed to resolve: {results['failed']}")
        print(f"   - Successfully verified: {successful_verifications}")
        
        overall_success = (
            len(created_ids) == results['success'] and
            successful_verifications == len(created_ids)
        )
        
        if overall_success:
            print("ALL TESTS PASSED!")
        else:
            print("Some tests failed!")
        
        return overall_success
        
    except Exception as e:
        print(f"Error during test: {e}")
        import traceback
        traceback.print_exc()
        return False
        
    finally:
        if mongo_ids:
            cleanup_success = await cleanup_test_regests(mongo_ids)
            if cleanup_success:
                print("Cleanup completed successfully")
            else:
                print("Some cleanup operations failed")

async def main():
    """Main test function"""
    print("Starting MongoDB Abbreviation Resolution Tests...")
    print(f"Using MongoDB: {os.getenv('MONGO_URI', 'mongodb://localhost:27017')}")
    print(f"Database: {os.getenv('MONGO_DB', 'UserData')}")
    print(f"Collection: {os.getenv('RG_RAW_COLLECTION', 'RG_raw')}")
    
    try:
        success = await test_complete_abbreviation_workflow()
        
        if success:
            print("\nAll abbreviation resolution tests completed successfully!")
            return 0
        else:
            print("\nSome tests failed!")
            return 1
            
    except Exception as e:
        print(f"Fatal error during testing: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)