"""Research workbench: documents -> quads -> resolved entities -> Bayesian claim beliefs.

The pipeline has four independent stages, each usable without the others:

* :mod:`quads`   - extract (subject, predicate, object, context) statements from passages
* :mod:`resolve` - entity resolution: which mentions are the same thing
* :mod:`truth`   - Bayesian truth discovery: how likely is each claim, and how reliable is each source
* :mod:`store`   - SQLite persistence, N-Quads export

The tutor (``learning``, ``belief``) is a separate, older layer that consumes the same graph.
"""
