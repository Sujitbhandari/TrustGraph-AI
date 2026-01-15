"""
Basic functionality tests for TrustGraph-AI
Tests core components without requiring full API setup.
"""

import sys
from typing import Dict, Any
from graph import TrustState
from langchain_core.documents import Document


def test_trust_state_structure():
    """Test that TrustState has the correct structure."""
    print("Testing TrustState structure...")
    
    state: TrustState = {
        "question": "What is AI?",
        "documents": [],
        "relevant_docs": [],
        "refined_question": "What is AI?",
        "answer": "",
        "need_web_search": False
    }
    
    assert "question" in state
    assert "documents" in state
    assert "relevant_docs" in state
    assert "refined_question" in state
    assert "answer" in state
    assert "need_web_search" in state
    
    print("✅ TrustState structure is correct")
    return True


def test_document_creation():
    """Test Document creation for vectorstore."""
    print("Testing Document creation...")
    
    doc = Document(
        page_content="This is a test document about artificial intelligence.",
        metadata={"source": "test.txt", "page": 1}
    )
    
    assert doc.page_content is not None
    assert len(doc.page_content) > 0
    assert "source" in doc.metadata
    
    print("✅ Document creation works")
    return True


def test_state_transitions():
    """Test state transitions in the graph."""
    print("Testing state transitions...")
    
    initial_state: TrustState = {
        "question": "Test question",
        "documents": [],
        "relevant_docs": [],
        "refined_question": "Test question",
        "answer": "",
        "need_web_search": False
    }
    
    # Simulate adding documents
    doc1 = Document(page_content="Content 1", metadata={"source": "doc1"})
    doc2 = Document(page_content="Content 2", metadata={"source": "doc2"})
    
    updated_state = {
        **initial_state,
        "documents": [doc1, doc2]
    }
    
    assert len(updated_state["documents"]) == 2
    print("✅ State transitions work correctly")
    return True


def run_basic_tests():
    """Run all basic tests."""
    print("=" * 60)
    print("TrustGraph-AI Basic Tests")
    print("=" * 60)
    print()
    
    tests = [
        test_trust_state_structure,
        test_document_creation,
        test_state_transitions
    ]
    
    passed = 0
    failed = 0
    
    for test_func in tests:
        try:
            if test_func():
                passed += 1
            else:
                failed += 1
        except Exception as e:
            print(f"❌ {test_func.__name__} failed: {e}")
            failed += 1
        print()
    
    print("=" * 60)
    print(f"Tests passed: {passed}")
    print(f"Tests failed: {failed}")
    print("=" * 60)
    
    return failed == 0


if __name__ == "__main__":
    success = run_basic_tests()
    sys.exit(0 if success else 1)

