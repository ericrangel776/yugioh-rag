"""Common card nicknames -> exact card titles, for name matching (`docs/specs/card-aliases.md`).

Rules for adding one: a widely used nickname, abbreviation or spelling variant; it means exactly
one card; it is not itself a card title or a word that usually means something else in a rules
question; and it has at least 3 letters or digits. `CardNameIndex` ignores an alias that is a real
title or whose card is not indexed.
"""

CARD_ALIASES: dict[str, str] = {
    # Hand traps
    "Ash": "Ash Blossom & Joyous Spring",
    "Ash Blossom": "Ash Blossom & Joyous Spring",
    "Ash Blossom and Joyous Spring": "Ash Blossom & Joyous Spring",
    "Imperm": "Infinite Impermanence",
    "Veiler": "Effect Veiler",
    "Nib": "Nibiru, the Primal Being",
    "Nibiru": "Nibiru, the Primal Being",
    "Maxx": 'Maxx "C"',
    "Droll": "Droll & Lock Bird",
    "Droll and Lock Bird": "Droll & Lock Bird",
    "Ghost Belle": "Ghost Belle & Haunted Mansion",
    "Belle": "Ghost Belle & Haunted Mansion",
    "Ghost Belle and Haunted Mansion": "Ghost Belle & Haunted Mansion",
    "Ogre": "Ghost Ogre & Snow Rabbit",
    "Ghost Ogre": "Ghost Ogre & Snow Rabbit",
    "Ghost Ogre and Snow Rabbit": "Ghost Ogre & Snow Rabbit",
    "Mourner": "Ghost Mourner & Moonlit Chill",
    "Gamma": "PSY-Framegear Gamma",
    "Shifter": "Dimension Shifter",
    "D Shifter": "Dimension Shifter",
    "DD Crow": "D.D. Crow",
    # Spells
    "Called by": "Called by the Grave",
    "CBTG": "Called by the Grave",
    "Crossout": "Crossout Designator",
    "Droplet": "Forbidden Droplet",
    "MST": "Mystical Space Typhoon",
    "Cosmic": "Cosmic Cyclone",
    "Feather Duster": "Harpie's Feather Duster",
    "HFD": "Harpie's Feather Duster",
    "Dark Ruler": "Dark Ruler No More",
    "DRNM": "Dark Ruler No More",
    "Super Poly": "Super Polymerization",
    "Poly": "Polymerization",
    "Desires": "Pot of Desires",
    "Prosperity": "Pot of Prosperity",
    "Extravagance": "Pot of Extravagance",
    "POG": "Pot of Greed",
    "Upstart": "Upstart Goblin",
    "OFO": "One for One",
    "Evenly": "Evenly Matched",
    "TTT": "Triple Tactics Talent",
    "SoRL": "Swords of Revealing Light",
    "Swords": "Swords of Revealing Light",
    # Traps
    "BoM": "Book of Moon",
    "Bottomless": "Bottomless Trap Hole",
    "BTH": "Bottomless Trap Hole",
    "Torrential": "Torrential Tribute",
    "Solemn Judgement": "Solemn Judgment",
    "CotH": "Call of the Haunted",
    "D Prison": "Dimensional Prison",
    "Compulse": "Compulsory Evacuation Device",
    "CED": "Compulsory Evacuation Device",
    # Monsters
    "Rai-Oh": "Thunder King Rai-Oh",
    "Apollousa": "Apollousa, Bow of the Goddess",
    "Accesscode": "Accesscode Talker",
    "Baronne": "Baronne de Fleur",
    "BEWD": "Blue-Eyes White Dragon",
    "DMG": "Dark Magician Girl",
}
