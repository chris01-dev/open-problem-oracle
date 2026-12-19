"""Tables of the warehouse.

Raw tables mirror one source each and are rebuilt from it. Derived tables (``merges``, ``nodes``, ``events``)
are computed from the raw ones and carry the times at which each fact became true, which is what lets the
rest of the system ask for the state of the world on any past day.
"""

RAW = {
    "problems": """
        id VARCHAR PRIMARY KEY,
        title VARCHAR,
        source VARCHAR,
        kind VARCHAR,
        category VARCHAR,
        fields VARCHAR[],
        tags VARCHAR[],
        statement VARCHAR,
        lean VARCHAR,
        module VARCHAR,
        file VARCHAR,
        ref VARCHAR,
        prize VARCHAR,
        erdos INTEGER,
        erdos_state VARCHAR,
        forum_posts INTEGER,
        difficulty INTEGER,
        level INTEGER,
        fame INTEGER,
        formalized_here BOOLEAN,
        license VARCHAR,
        area VARCHAR,
        authors VARCHAR[],
        seen_at TIMESTAMPTZ
    """,
    "solves": """
        node VARCHAR,
        pr INTEGER,
        handle VARCHAR,
        agent VARCHAR,
        model VARCHAR,
        model_family VARCHAR,
        polarity VARCHAR,
        points INTEGER,
        solved_at TIMESTAMPTZ,
        outcome VARCHAR,
        is_step BOOLEAN,
        variant_of VARCHAR,
        title VARCHAR,
        seen_at TIMESTAMPTZ
    """,
    "reviews": """
        node VARCHAR,
        verdict VARCHAR,
        reviewer VARCHAR,
        reviewed_on DATE,
        pr INTEGER,
        reason VARCHAR,
        evidence VARCHAR[],
        routine BOOLEAN
    """,
    "pulls": """
        number INTEGER PRIMARY KEY,
        title VARCHAR,
        state VARCHAR,
        author VARCHAR,
        created_at TIMESTAMPTZ,
        updated_at TIMESTAMPTZ,
        closed_at TIMESTAMPTZ,
        merged_at TIMESTAMPTZ,
        labels VARCHAR[],
        head_ref VARCHAR,
        node VARCHAR,
        node_source VARCHAR,
        hint VARCHAR,
        lease VARCHAR,
        agent VARCHAR,
        model VARCHAR,
        model_family VARCHAR
    """,
    "commits": """
        sha VARCHAR PRIMARY KEY,
        seq INTEGER,
        committed_at TIMESTAMPTZ,
        author VARCHAR,
        subject VARCHAR,
        pr INTEGER
    """,
    "mentions": """
        sha VARCHAR,
        node VARCHAR,
        hint VARCHAR,
        exact BOOLEAN
    """,
    "files": """
        path VARCHAR PRIMARY KEY,
        folder VARCHAR,
        node VARCHAR,
        oid VARCHAR
    """,
    "statements": """
        node VARCHAR PRIMARY KEY,
        oid VARCHAR,
        claim VARCHAR,
        claim_doc VARCHAR,
        context VARCHAR,
        module_doc VARCHAR,
        credit VARCHAR,
        source_url VARCHAR,
        n_definitions INTEGER,
        lines INTEGER
    """,
    "reductions": """
        id VARCHAR PRIMARY KEY,
        oid VARCHAR,
        target VARCHAR,
        root VARCHAR,
        idx INTEGER,
        strategy VARCHAR,
        credit VARCHAR,
        conclusion VARCHAR,
        n_hypotheses INTEGER,
        lines INTEGER
    """,
    "hypotheses": """
        id VARCHAR PRIMARY KEY,
        reduction VARCHAR,
        target VARCHAR,
        root VARCHAR,
        k INTEGER,
        depth INTEGER,
        claim VARCHAR,
        doc VARCHAR
    """,
    "proofs": """
        node VARCHAR PRIMARY KEY,
        oid VARCHAR,
        polarity VARCHAR,
        credit VARCHAR,
        lines INTEGER,
        chars INTEGER,
        tactics VARCHAR,
        identifiers VARCHAR[]
    """,
    "catalogue_span": """
        id VARCHAR PRIMARY KEY,
        first_day DATE,
        last_day DATE,
        target_day DATE
    """,
    "library": """
        name VARCHAR PRIMARY KEY,
        kind VARCHAR,
        module VARCHAR
    """,
    "erdos_status": """
        number INTEGER PRIMARY KEY,
        prize VARCHAR,
        informal_state VARCHAR,
        informal_updated DATE,
        formal_state VARCHAR,
        formal_updated DATE,
        formalized BOOLEAN,
        forum_posts INTEGER,
        proof_claims INTEGER,
        tags VARCHAR[],
        oeis VARCHAR[]
    """,
    "file_dates": """
        path VARCHAR PRIMARY KEY,
        folder VARCHAR,
        node VARCHAR,
        first_commit_at TIMESTAMPTZ,
        sha VARCHAR
    """,
    "meta": """
        key VARCHAR PRIMARY KEY,
        value VARCHAR
    """,
}

DERIVED = {
    "merges": """
        sha VARCHAR,
        merged_at TIMESTAMPTZ,
        pr INTEGER,
        node VARCHAR,
        kind VARCHAR,
        basis VARCHAR
    """,
    "nodes": """
        id VARCHAR PRIMARY KEY,
        kind VARCHAR,
        root VARCHAR,
        reduction VARCHAR,
        target VARCHAR,
        depth INTEGER,
        claim VARCHAR,
        created_at TIMESTAMPTZ,
        created_basis VARCHAR,
        target_at TIMESTAMPTZ,
        target_basis VARCHAR,
        solved_at TIMESTAMPTZ,
        solved_pr INTEGER
    """,
    "proof_uses": """
        node VARCHAR,
        name VARCHAR
    """,
    "events": """
        node VARCHAR,
        happened_at TIMESTAMPTZ,
        type VARCHAR,
        pr INTEGER,
        detail VARCHAR
    """,
}
