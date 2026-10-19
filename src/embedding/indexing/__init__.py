"""Building, updating, querying and migrating whole-document indexes; standard library only.

Encoders are injected (`embedding.index_builder.BatchEmbedder`), so nothing here loads a
model, FAISS or a database unless a caller passes one in.
"""
