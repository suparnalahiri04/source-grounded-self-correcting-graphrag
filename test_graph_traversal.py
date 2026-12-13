from src.pipeline import Config, HybridStore

store = HybridStore.__new__(HybridStore)
store.cfg = Config()
store.triplets = [
    dict(subject=a, relation='LINKS_TO', object=b, evidence=f'{a} links to {b}')
    for a,b in [('AlphaTech','Nexis Logistics'), ('Nexis Logistics','Vanguard Shipping'), ('Vanguard Shipping','Sanctions List'), ('Kestrel DB','Analytics')]
]
def check(name, actual, expected):
    assert actual == expected, (name, actual, expected)
    print(f'{name}: PASS')
check('Two hops', store._graph_retrieve('ALPHATECH?'), store.triplets[:2])
store.cfg.max_hops = 3
check('Three hops', store._graph_retrieve('AlphaTech'), store.triplets[:3])
check('No matching entity', store._graph_retrieve('Unknown company'), [])
check('No partial entity match', store._graph_retrieve('AlphaTechnology'), [])
check('Normalized punctuation', store._graph_retrieve('Nexis-Logistics')[:2], store.triplets[:2])
store.cfg.max_graph_triplets = 1
check('Graph budget', len(store._graph_retrieve('AlphaTech')), 1)
print('FINAL RESULT: 6/6 tests passed')
