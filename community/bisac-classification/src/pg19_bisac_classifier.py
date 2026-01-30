#!/usr/bin/env python3
"""
PG-19 BISAC Dual-Method Classifier

Maps the PG-19 corpus to BISAC (Book Industry Standards and Communications)
subject codes using a DUAL-METHOD approach:

1. KEYWORD MATCHING: Traditional keyword-based classification
   - Fast, interpretable, no model required
   - Limited to exact/partial keyword matches

2. RKHS SEMANTIC EMBEDDING: Kernel-based similarity classification
   - Uses cosine/RBF kernels for semantic similarity
   - Captures meaning beyond exact keywords
   - Leverages category prototype embeddings

The dual-method approach combines both scores with tunable weights,
providing more robust classification than either method alone.

Produces a three-level hierarchy matching BISAC structure:
- Level 1: Major category (e.g., HISTORY)
- Level 2: Subcategory (e.g., HISTORY / Military)
- Level 3: Sub-subcategory (e.g., HISTORY / Military / Naval)

Usage:
    python pg19_bisac_classifier.py --classify
    python pg19_bisac_classifier.py --classify --method dual  # Use both methods
    python pg19_bisac_classifier.py --report
    python pg19_bisac_classifier.py --export bisac_mapping.json
"""

import json
import re
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set, Any
from dataclasses import dataclass, field
from collections import defaultdict, Counter
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Import RKHS kernel library for semantic classification
try:
    from codexes.modules.rkhs.kernels import (
        cosine_kernel, rbf_kernel, compute_kernel,
        KernelType, KernelConfig
    )
    RKHS_KERNELS_AVAILABLE = True
except ImportError:
    try:
        from .kernels import (
            cosine_kernel, rbf_kernel, compute_kernel,
            KernelType, KernelConfig
        )
        RKHS_KERNELS_AVAILABLE = True
    except ImportError:
        RKHS_KERNELS_AVAILABLE = False
        logger.warning("RKHS kernel library not available - falling back to keyword-only mode")

# Paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data" / "pg19_universe"


# =============================================================================
# BISAC HIERARCHY DEFINITION (2025 Edition - Relevant to PG-19)
# =============================================================================

BISAC_HIERARCHY = {
    "FIC": {
        "name": "FICTION",
        "subcategories": {
            "FIC000000": {"name": "General", "keywords": []},
            "FIC002000": {"name": "Action & Adventure", "keywords": ["adventure", "quest", "expedition", "voyage", "explorer", "peril", "danger", "escape"]},
            "FIC004000": {"name": "Anthologies (multiple authors)", "keywords": ["anthology", "various", "collected stories", "multiple authors"]},
            "FIC009000": {
                "name": "Fantasy",
                "keywords": ["fantasy", "magic", "wizard", "dragon", "fairy", "enchant", "spell", "sorcerer", "mythical"],
                "sub": {
                    "FIC009010": {"name": "Contemporary", "keywords": []},
                    "FIC009020": {"name": "Epic", "keywords": ["epic", "saga", "kingdom"]},
                    "FIC009030": {"name": "Historical", "keywords": ["historical fantasy"]},
                }
            },
            "FIC010000": {"name": "Fairy Tales, Folk Tales, Legends & Mythology", "keywords": ["fairy tale", "folk tale", "legend", "myth", "fable", "folklore"]},
            "FIC014000": {
                "name": "Historical",
                "keywords": ["historical novel", "historical fiction"],
                "sub": {
                    "FIC014010": {"name": "Ancient", "keywords": ["ancient", "roman", "greek", "egypt", "babylon"]},
                    "FIC014020": {"name": "Medieval", "keywords": ["medieval", "middle ages", "knight", "castle", "crusade"]},
                    "FIC014030": {"name": "Renaissance", "keywords": ["renaissance", "tudor", "elizabethan"]},
                    "FIC014050": {"name": "Civil War Era", "keywords": ["civil war"]},
                    "FIC014060": {"name": "World War I", "keywords": ["world war i", "great war", "wwi"]},
                    "FIC014070": {"name": "World War II", "keywords": ["world war ii", "wwii", "nazi"]},
                }
            },
            "FIC015000": {"name": "Horror", "keywords": ["horror", "terror", "nightmare", "haunted", "ghost", "vampire", "monster", "dread", "macabre"]},
            "FIC019000": {"name": "Literary", "keywords": ["literary fiction", "literary novel"]},
            "FIC022000": {
                "name": "Mystery & Detective",
                "keywords": ["mystery", "detective", "murder", "crime", "sleuth", "investigation", "whodunit", "clue"],
                "sub": {
                    "FIC022010": {"name": "Amateur Sleuth", "keywords": ["amateur detective", "amateur sleuth"]},
                    "FIC022020": {"name": "Cozy", "keywords": ["cozy mystery"]},
                    "FIC022030": {"name": "Hard-Boiled", "keywords": ["hard-boiled", "noir"]},
                    "FIC022060": {"name": "Historical", "keywords": ["historical mystery"]},
                    "FIC022070": {"name": "Police Procedural", "keywords": ["police", "scotland yard", "inspector"]},
                }
            },
            "FIC027000": {
                "name": "Romance",
                "keywords": ["romance", "love story", "passion", "heart", "beloved"],
                "sub": {
                    "FIC027010": {"name": "Contemporary", "keywords": []},
                    "FIC027050": {"name": "Historical", "keywords": ["regency", "victorian romance"]},
                    "FIC027070": {"name": "Gothic", "keywords": ["gothic romance", "dark romance"]},
                }
            },
            "FIC028000": {
                "name": "Science Fiction",
                "keywords": ["science fiction", "sci-fi", "space", "future", "alien", "robot", "dystopia", "utopia", "interplanetary"],
                "sub": {
                    "FIC028010": {"name": "Adventure", "keywords": ["space adventure", "space opera"]},
                    "FIC028030": {"name": "Apocalyptic & Post-Apocalyptic", "keywords": ["apocalypse", "post-apocalyptic", "end of world"]},
                    "FIC028050": {"name": "Military", "keywords": ["military sci-fi", "space war"]},
                    "FIC028070": {"name": "Time Travel", "keywords": ["time travel", "time machine"]},
                }
            },
            "FIC030000": {"name": "Short Stories (single author)", "keywords": ["short stories", "tales", "collected stories"]},
            "FIC031000": {"name": "Thrillers", "keywords": ["thriller", "suspense", "espionage", "spy", "conspiracy"]},
            "FIC033000": {"name": "Westerns", "keywords": ["western", "cowboy", "frontier", "prairie", "ranch", "outlaw"]},
            "FIC042000": {
                "name": "War & Military",
                "keywords": ["war fiction", "military fiction", "soldier", "battle", "army", "regiment"],
                "sub": {
                    "FIC042060": {"name": "Civil War", "keywords": ["civil war"]},
                    "FIC042080": {"name": "World War I", "keywords": ["world war i", "great war"]},
                    "FIC042090": {"name": "World War II", "keywords": ["world war ii", "wwii"]},
                }
            },
            "FIC047000": {
                "name": "Sea Stories",
                "keywords": ["sea story", "naval fiction", "ship", "sailor", "captain", "voyage", "mariner", "nautical", "ocean", "maritime"],
            },
            "FIC048000": {"name": "Jewish", "keywords": ["jewish fiction", "yiddish"]},
            "FIC049000": {"name": "African American", "keywords": ["african american fiction", "negro", "colored"]},
            "FIC050000": {"name": "Satire", "keywords": ["satire", "satirical"]},
            "FIC051000": {"name": "Sagas", "keywords": ["saga", "family saga", "generational"]},
            "FIC056000": {"name": "Dystopian", "keywords": ["dystopia", "totalitarian", "oppressive regime"]},
            "FIC066000": {"name": "Small Town & Rural", "keywords": ["small town", "rural", "village", "country life"]},
            "FIC072000": {"name": "LGBTQ+", "keywords": []},
            "FIC082000": {"name": "Urban Life", "keywords": ["urban", "city life", "metropolitan"]},
        }
    },
    "HIS": {
        "name": "HISTORY",
        "subcategories": {
            "HIS000000": {"name": "General", "keywords": ["history", "historical"]},
            "HIS002000": {
                "name": "Ancient",
                "keywords": ["ancient history", "antiquity", "classical"],
                "sub": {
                    "HIS002010": {"name": "Greece", "keywords": ["ancient greece", "greek history", "athens", "sparta", "hellenistic"]},
                    "HIS002020": {"name": "Rome", "keywords": ["ancient rome", "roman history", "roman empire", "caesar", "latin"]},
                    "HIS002030": {"name": "Egypt", "keywords": ["ancient egypt", "pharaoh", "pyramid", "nile"]},
                }
            },
            "HIS010000": {"name": "Canada", "keywords": ["canada", "canadian history", "quebec", "ontario", "dominion"]},
            "HIS015000": {
                "name": "Europe",
                "keywords": ["european history", "europe"],
                "sub": {
                    "HIS015020": {"name": "France", "keywords": ["france", "french history", "paris", "napoleon", "revolution"]},
                    "HIS015030": {"name": "Germany", "keywords": ["germany", "german history", "prussia", "bismarck"]},
                    "HIS015040": {"name": "Great Britain", "keywords": ["britain", "british history", "england", "english history", "scotland", "wales", "ireland"]},
                    "HIS015050": {"name": "Ireland", "keywords": ["ireland", "irish history", "dublin"]},
                    "HIS015060": {"name": "Italy", "keywords": ["italy", "italian history", "rome", "florence", "venice"]},
                    "HIS015090": {"name": "Russia & Former Soviet Union", "keywords": ["russia", "russian history", "moscow", "czar", "tsar"]},
                    "HIS015100": {"name": "Spain & Portugal", "keywords": ["spain", "spanish history", "portugal", "iberian"]},
                }
            },
            "HIS017000": {"name": "Jewish", "keywords": ["jewish history", "israel", "hebrew", "zionism"]},
            "HIS019000": {"name": "Middle East", "keywords": ["middle east", "ottoman", "turkey", "persia", "arabia"]},
            "HIS021000": {
                "name": "Military",
                "keywords": ["military history", "war", "battle", "army", "warfare"],
                "sub": {
                    "HIS021010": {"name": "Aviation", "keywords": ["aviation history", "air force", "aircraft", "flying"]},
                    "HIS021020": {"name": "Biological & Chemical Warfare", "keywords": ["chemical warfare", "biological warfare", "gas"]},
                    "HIS021030": {"name": "Naval", "keywords": ["naval history", "navy", "ship", "fleet", "admiral", "battleship", "warship", "submarine"]},
                    "HIS021040": {"name": "Strategy", "keywords": ["military strategy", "tactics", "campaign"]},
                    "HIS021050": {"name": "Tank Warfare", "keywords": ["tank", "armor", "armored"]},
                    "HIS021060": {"name": "Uniforms", "keywords": ["uniform", "military dress"]},
                    "HIS021070": {"name": "Weapons", "keywords": ["weapons", "artillery", "firearms", "ordnance"]},
                    "HIS021080": {"name": "Vehicles", "keywords": ["military vehicles"]},
                    "HIS021090": {"name": "Wars & Conflicts (unspecified)", "keywords": []},
                }
            },
            "HIS027000": {
                "name": "United States",
                "keywords": ["united states history", "american history", "america"],
                "sub": {
                    "HIS027010": {"name": "Colonial Period (1600-1775)", "keywords": ["colonial", "pilgrim", "puritan", "jamestown"]},
                    "HIS027020": {"name": "Revolutionary Period (1775-1800)", "keywords": ["revolutionary war", "independence", "1776", "founding fathers"]},
                    "HIS027030": {"name": "19th Century", "keywords": ["19th century america", "antebellum", "gilded age"]},
                    "HIS027040": {"name": "Civil War Period (1850-1877)", "keywords": ["civil war", "confederate", "union", "lincoln", "slavery"]},
                    "HIS027050": {"name": "20th Century", "keywords": ["20th century america"]},
                    "HIS027070": {"name": "State & Local", "keywords": ["state history", "local history"]},
                }
            },
            "HIS031000": {
                "name": "Wars & Conflicts",
                "keywords": ["war", "conflict", "battle"],
                "sub": {
                    "HIS031010": {"name": "Napoleonic Wars (1800-1815)", "keywords": ["napoleonic", "napoleon", "waterloo", "trafalgar"]},
                    "HIS031020": {"name": "World War I", "keywords": ["world war i", "wwi", "great war", "1914", "1918", "trenches"]},
                    "HIS031030": {"name": "World War II", "keywords": ["world war ii", "wwii", "1939", "1945", "hitler", "nazi"]},
                    "HIS031040": {"name": "Korean War", "keywords": ["korean war"]},
                    "HIS031050": {"name": "Vietnam War", "keywords": ["vietnam war"]},
                }
            },
            "HIS037000": {
                "name": "Modern",
                "keywords": ["modern history"],
                "sub": {
                    "HIS037030": {"name": "17th Century", "keywords": ["17th century", "1600s", "seventeenth century"]},
                    "HIS037040": {"name": "18th Century", "keywords": ["18th century", "1700s", "eighteenth century"]},
                    "HIS037050": {"name": "19th Century", "keywords": ["19th century", "1800s", "nineteenth century", "victorian"]},
                    "HIS037070": {"name": "20th Century", "keywords": ["20th century", "1900s", "twentieth century"]},
                }
            },
            "HIS039000": {"name": "Asia", "keywords": ["asian history", "asia", "china", "japan", "india", "orient"]},
            "HIS041000": {"name": "Africa", "keywords": ["african history", "africa"]},
            "HIS054000": {"name": "Social History", "keywords": ["social history", "everyday life", "customs"]},
            "HIS058000": {"name": "Maritime History & Piracy", "keywords": ["maritime history", "piracy", "pirate", "buccaneer", "privateer"]},
        }
    },
    "BIO": {
        "name": "BIOGRAPHY & AUTOBIOGRAPHY",
        "subcategories": {
            "BIO000000": {"name": "General", "keywords": ["biography", "life of", "autobiography", "memoir", "memoirs"]},
            "BIO002000": {"name": "Artists, Architects, Photographers", "keywords": ["artist biography", "painter", "sculptor"]},
            "BIO006000": {"name": "Historical", "keywords": ["historical biography", "historical figure"]},
            "BIO007000": {"name": "Educators", "keywords": ["educator biography", "teacher"]},
            "BIO008000": {"name": "Literary Figures", "keywords": ["literary biography", "poet biography", "author biography", "writer"]},
            "BIO010000": {"name": "Military", "keywords": ["military biography", "general", "admiral", "soldier"]},
            "BIO011000": {"name": "Musicians", "keywords": ["musician biography", "composer", "singer"]},
            "BIO014000": {"name": "Political", "keywords": ["political biography", "president", "statesman", "politician", "king", "queen", "emperor"]},
            "BIO015000": {"name": "Adventurers & Explorers", "keywords": ["explorer biography", "adventurer"]},
            "BIO016000": {"name": "Royalty", "keywords": ["royalty", "royal family", "monarch", "prince", "princess"]},
            "BIO017000": {"name": "Scientists", "keywords": ["scientist biography", "inventor"]},
            "BIO018000": {"name": "Religious", "keywords": ["religious biography", "saint", "missionary", "clergy"]},
            "BIO022000": {"name": "Women", "keywords": ["women's biography", "woman's life"]},
            "BIO024000": {"name": "Philosophers", "keywords": ["philosopher biography"]},
            "BIO026000": {"name": "Personal Memoirs", "keywords": ["personal memoir", "reminiscences"]},
        }
    },
    "POE": {
        "name": "POETRY",
        "subcategories": {
            "POE000000": {"name": "General", "keywords": ["poetry", "poems", "verse", "poetical"]},
            "POE003000": {"name": "American", "keywords": ["american poetry", "american poet"]},
            "POE005000": {
                "name": "Anthologies (multiple authors)",
                "keywords": ["poetry anthology", "collected poems", "various poets"]
            },
            "POE007000": {"name": "English, Irish, Scottish, Welsh", "keywords": ["english poetry", "british poetry", "irish poetry"]},
            "POE008000": {"name": "Epic", "keywords": ["epic poetry", "epic poem"]},
            "POE011000": {"name": "European", "keywords": ["european poetry", "french poetry", "german poetry", "italian poetry"]},
            "POE014000": {"name": "Subjects & Themes / Death, Grief, Loss", "keywords": ["elegy", "grief", "death poetry"]},
            "POE015000": {"name": "Subjects & Themes / Love & Erotica", "keywords": ["love poetry", "erotic poetry", "sonnets"]},
            "POE016000": {"name": "Subjects & Themes / Nature", "keywords": ["nature poetry"]},
            "POE017000": {"name": "Subjects & Themes / Religious", "keywords": ["religious poetry", "hymn", "devotional poetry"]},
            "POE023000": {"name": "Ancient & Classical", "keywords": ["classical poetry", "greek poetry", "latin poetry", "homer", "virgil"]},
        }
    },
    "DRA": {
        "name": "DRAMA",
        "subcategories": {
            "DRA000000": {"name": "General", "keywords": ["drama", "play", "theatre", "theater", "stage"]},
            "DRA001000": {"name": "American", "keywords": ["american drama", "american play"]},
            "DRA003000": {"name": "Anthologies (multiple authors)", "keywords": ["drama anthology", "collected plays"]},
            "DRA004000": {"name": "European / English, Irish, Scottish, Welsh", "keywords": ["english drama", "british drama", "shakespeare"]},
            "DRA006000": {"name": "European / French", "keywords": ["french drama", "moliere"]},
            "DRA013000": {"name": "Ancient & Classical", "keywords": ["greek drama", "greek tragedy", "sophocles", "euripides", "aristophanes"]},
            "DRA016000": {"name": "Shakespeare", "keywords": ["shakespeare", "shakespearean"]},
        }
    },
    "REL": {
        "name": "RELIGION",
        "subcategories": {
            "REL000000": {"name": "General", "keywords": ["religion", "religious", "faith", "spiritual"]},
            "REL006000": {
                "name": "Biblical Studies",
                "keywords": ["bible", "biblical", "scripture", "testament", "gospel"],
                "sub": {
                    "REL006050": {"name": "New Testament", "keywords": ["new testament", "gospel"]},
                    "REL006060": {"name": "Old Testament", "keywords": ["old testament", "hebrew bible"]},
                    "REL006070": {"name": "Commentaries", "keywords": ["bible commentary"]},
                }
            },
            "REL012000": {"name": "Buddhism", "keywords": ["buddhism", "buddha", "buddhist"]},
            "REL015000": {"name": "Catholicism", "keywords": ["catholic", "catholicism", "pope", "mass"]},
            "REL016000": {"name": "Christian Church / General", "keywords": ["church history", "christian history"]},
            "REL023000": {"name": "Christianity / Anglican", "keywords": ["anglican", "church of england", "episcopal"]},
            "REL027000": {"name": "Christianity / Baptist", "keywords": ["baptist"]},
            "REL037000": {"name": "Christianity / Methodist", "keywords": ["methodist", "wesley"]},
            "REL044000": {"name": "Christianity / Protestant", "keywords": ["protestant", "reformation"]},
            "REL047000": {"name": "Christianity / Quaker", "keywords": ["quaker", "friends", "society of friends"]},
            "REL051000": {"name": "Devotional", "keywords": ["devotional", "meditation", "prayer"]},
            "REL055000": {"name": "Hinduism", "keywords": ["hindu", "hinduism", "vedic"]},
            "REL037000": {"name": "Islam", "keywords": ["islam", "muslim", "quran", "koran", "mohammed", "mohammedan"]},
            "REL040000": {"name": "Judaism", "keywords": ["judaism", "jewish religion", "talmud", "torah"]},
            "REL067000": {"name": "Mysticism", "keywords": ["mysticism", "mystic"]},
            "REL093000": {"name": "Spiritualism", "keywords": ["spiritualism", "seance", "medium"]},
            "REL070000": {"name": "Sermons", "keywords": ["sermon", "homily", "preaching"]},
        }
    },
    "PHI": {
        "name": "PHILOSOPHY",
        "subcategories": {
            "PHI000000": {"name": "General", "keywords": ["philosophy", "philosophical"]},
            "PHI002000": {"name": "Aesthetics", "keywords": ["aesthetics", "beauty", "art philosophy"]},
            "PHI004000": {"name": "Epistemology (Theory of Knowledge)", "keywords": ["epistemology", "knowledge"]},
            "PHI005000": {"name": "Ethics & Moral Philosophy", "keywords": ["ethics", "moral philosophy", "morality"]},
            "PHI006000": {"name": "Free Will & Determinism", "keywords": ["free will", "determinism"]},
            "PHI009000": {"name": "History & Surveys / Ancient & Classical", "keywords": ["ancient philosophy", "plato", "aristotle", "socrates"]},
            "PHI011000": {"name": "History & Surveys / Medieval", "keywords": ["medieval philosophy", "scholastic"]},
            "PHI012000": {"name": "History & Surveys / Modern", "keywords": ["modern philosophy", "enlightenment", "kant", "hegel"]},
            "PHI016000": {"name": "Logic", "keywords": ["logic", "reasoning"]},
            "PHI019000": {"name": "Metaphysics", "keywords": ["metaphysics", "ontology", "being"]},
            "PHI022000": {"name": "Political", "keywords": ["political philosophy"]},
        }
    },
    "SCI": {
        "name": "SCIENCE",
        "subcategories": {
            "SCI000000": {"name": "General", "keywords": ["science", "scientific"]},
            "SCI004000": {"name": "Astronomy", "keywords": ["astronomy", "star", "planet", "cosmos", "telescope"]},
            "SCI007000": {"name": "Life Sciences / Biology", "keywords": ["biology", "natural history", "organism"]},
            "SCI008000": {"name": "Life Sciences / Botany", "keywords": ["botany", "plant", "flora", "flower"]},
            "SCI011000": {"name": "Chemistry", "keywords": ["chemistry", "chemical"]},
            "SCI019000": {"name": "Earth Sciences / Geology", "keywords": ["geology", "geological", "rock", "mineral"]},
            "SCI020000": {"name": "Earth Sciences / Meteorology & Climatology", "keywords": ["weather", "climate", "meteorology"]},
            "SCI024000": {"name": "Energy", "keywords": ["energy", "power"]},
            "SCI027000": {"name": "Life Sciences / Evolution", "keywords": ["evolution", "darwin", "natural selection"]},
            "SCI034000": {"name": "History", "keywords": ["history of science"]},
            "SCI070000": {"name": "Life Sciences / Zoology", "keywords": ["zoology", "animal", "fauna", "beast"]},
            "SCI075000": {"name": "Physics", "keywords": ["physics", "physical"]},
        }
    },
    "NAT": {
        "name": "NATURE",
        "subcategories": {
            "NAT000000": {"name": "General", "keywords": ["nature", "natural world", "outdoors"]},
            "NAT001000": {"name": "Animals / General", "keywords": ["animals", "wildlife", "creature"]},
            "NAT004000": {"name": "Animals / Birds", "keywords": ["bird", "ornithology", "avian"]},
            "NAT007000": {"name": "Animals / Fish", "keywords": ["fish", "ichthyology"]},
            "NAT011000": {"name": "Animals / Horses", "keywords": ["horse", "equine"]},
            "NAT012000": {"name": "Animals / Insects & Spiders", "keywords": ["insect", "entomology", "butterfly"]},
            "NAT013000": {"name": "Animals / Mammals", "keywords": ["mammal"]},
            "NAT016000": {"name": "Animals / Reptiles & Amphibians", "keywords": ["reptile", "snake", "lizard", "frog"]},
            "NAT019000": {"name": "Ecology", "keywords": ["ecology", "ecosystem", "environment"]},
            "NAT025000": {"name": "Plants / Flowers", "keywords": ["flower", "wildflower", "garden"]},
            "NAT027000": {"name": "Plants / Trees", "keywords": ["tree", "forest", "woodland"]},
            "NAT037000": {"name": "Regional", "keywords": ["regional nature"]},
            "NAT038000": {"name": "Seashells", "keywords": ["shell", "seashell", "conch"]},
        }
    },
    "TRV": {
        "name": "TRAVEL",
        "subcategories": {
            "TRV000000": {"name": "General", "keywords": ["travel", "journey", "voyage", "expedition"]},
            "TRV003000": {"name": "Africa", "keywords": ["africa travel", "african travel"]},
            "TRV006000": {"name": "Asia", "keywords": ["asia travel", "china travel", "japan travel", "india travel"]},
            "TRV009000": {"name": "Europe", "keywords": ["europe travel", "european travel"]},
            "TRV015000": {"name": "Middle East", "keywords": ["middle east travel", "holy land"]},
            "TRV019000": {"name": "Polar Regions", "keywords": ["arctic", "antarctic", "polar", "north pole", "south pole"]},
            "TRV024000": {"name": "United States", "keywords": ["america travel", "united states travel"]},
            "TRV026000": {"name": "Essays & Travelogues", "keywords": ["travelogue", "travel writing", "travel essay"]},
        }
    },
    "LIT": {
        "name": "LITERARY COLLECTIONS",
        "subcategories": {
            "LIT000000": {"name": "General", "keywords": ["literary collection", "collected works", "complete works"]},
            "LIT004000": {"name": "American", "keywords": ["american literature"]},
            "LIT004050": {"name": "Asian", "keywords": ["asian literature", "oriental literature", "chinese literature"]},
            "LIT004090": {"name": "Canadian", "keywords": ["canadian literature"]},
            "LIT004110": {"name": "Caribbean & Latin American", "keywords": ["latin american literature"]},
            "LIT004120": {"name": "English, Irish, Scottish, Welsh", "keywords": ["english literature", "british literature"]},
            "LIT004130": {"name": "European", "keywords": ["european literature", "french literature", "german literature"]},
            "LIT004150": {"name": "Russian & Former Soviet Union", "keywords": ["russian literature"]},
            "LIT007000": {"name": "Diaries & Journals", "keywords": ["diary", "journal", "diaries"]},
            "LIT008000": {"name": "Drama", "keywords": ["drama collection"]},
            "LIT014000": {"name": "Essays", "keywords": ["essay", "essays", "essayist"]},
            "LIT015000": {"name": "Letters", "keywords": ["letters", "correspondence", "epistolary"]},
            "LIT017000": {"name": "Speeches", "keywords": ["speech", "speeches", "oration", "address"]},
        }
    },
    "LCO": {
        "name": "LITERARY CRITICISM",
        "subcategories": {
            "LCO000000": {"name": "General", "keywords": ["literary criticism", "literary analysis"]},
            "LCO004000": {"name": "American", "keywords": ["american literary criticism"]},
            "LCO004050": {"name": "Asian", "keywords": ["asian literary criticism"]},
            "LCO004120": {"name": "European / English, Irish, Scottish, Welsh", "keywords": ["english literary criticism"]},
            "LCO008000": {"name": "Drama", "keywords": ["drama criticism"]},
            "LCO011000": {"name": "Poetry", "keywords": ["poetry criticism"]},
            "LCO016000": {"name": "Shakespeare", "keywords": ["shakespeare criticism"]},
            "LCO019000": {"name": "Ancient & Classical", "keywords": ["classical criticism"]},
            "LCO020000": {"name": "Renaissance", "keywords": ["renaissance criticism"]},
        }
    },
    "SOC": {
        "name": "SOCIAL SCIENCE",
        "subcategories": {
            "SOC000000": {"name": "General", "keywords": ["social science"]},
            "SOC002000": {"name": "Anthropology", "keywords": ["anthropology", "ethnography"]},
            "SOC003000": {"name": "Archaeology", "keywords": ["archaeology", "excavation", "artifact"]},
            "SOC006000": {"name": "Customs & Traditions", "keywords": ["customs", "traditions", "folklore", "manners"]},
            "SOC007000": {"name": "Demography", "keywords": ["demography", "population"]},
            "SOC008000": {"name": "Ethnic Studies", "keywords": ["ethnic studies"]},
            "SOC010000": {"name": "Feminism & Feminist Theory", "keywords": ["feminism", "women's rights", "suffrage"]},
            "SOC015000": {"name": "Human Geography", "keywords": ["geography", "human geography"]},
            "SOC026000": {"name": "Sociology", "keywords": ["sociology", "social"]},
            "SOC028000": {"name": "Slavery", "keywords": ["slavery", "slave", "abolitionism", "abolition"]},
            "SOC055000": {"name": "Social Classes & Economic Disparity", "keywords": ["class", "poverty", "wealth"]},
        }
    },
    "POL": {
        "name": "POLITICAL SCIENCE",
        "subcategories": {
            "POL000000": {"name": "General", "keywords": ["politics", "political"]},
            "POL005000": {"name": "Comparative Politics", "keywords": ["comparative politics"]},
            "POL007000": {"name": "Political Freedom", "keywords": ["liberty", "freedom", "rights"]},
            "POL010000": {"name": "History & Theory", "keywords": ["political theory", "political history"]},
            "POL011000": {"name": "International Relations", "keywords": ["international relations", "diplomacy", "foreign policy"]},
            "POL012000": {"name": "Imperialism", "keywords": ["imperialism", "colonialism", "empire"]},
            "POL017000": {"name": "Political Ideologies / Communism, Post-Communism & Socialism", "keywords": ["communism", "socialism", "marxism"]},
            "POL019000": {"name": "Political Ideologies / Democracy", "keywords": ["democracy", "democratic"]},
            "POL020000": {"name": "Political Ideologies / Fascism & Totalitarianism", "keywords": ["fascism", "totalitarian"]},
            "POL028000": {"name": "Public Policy / General", "keywords": ["public policy"]},
            "POL040000": {"name": "American Government", "keywords": ["american government", "congress", "constitution"]},
            "POL042000": {"name": "World / European", "keywords": ["european politics"]},
        }
    },
    "BUS": {
        "name": "BUSINESS & ECONOMICS",
        "subcategories": {
            "BUS000000": {"name": "General", "keywords": ["business", "economics", "commerce", "trade"]},
            "BUS022000": {"name": "Economic History", "keywords": ["economic history"]},
            "BUS023000": {"name": "Economic Conditions", "keywords": ["economic conditions"]},
            "BUS039000": {"name": "Free Enterprise & Capitalism", "keywords": ["capitalism", "free market"]},
            "BUS069000": {"name": "Economics / Theory", "keywords": ["economic theory"]},
            "BUS079000": {"name": "Government & Business", "keywords": ["government and business"]},
        }
    },
    "JUV": {
        "name": "JUVENILE FICTION",
        "subcategories": {
            "JUV000000": {"name": "General", "keywords": ["juvenile", "children's", "child", "boys", "girls", "young readers"]},
            "JUV001000": {"name": "Action & Adventure", "keywords": ["adventure for children", "boys' adventure"]},
            "JUV002000": {"name": "Animals", "keywords": ["animal stories for children"]},
            "JUV012000": {"name": "Fairy Tales & Folklore", "keywords": ["fairy tales for children", "nursery"]},
            "JUV013000": {"name": "Family", "keywords": ["family stories"]},
            "JUV016000": {"name": "Historical", "keywords": ["historical fiction for children"]},
            "JUV028000": {"name": "Readers / Chapter Books", "keywords": ["chapter book"]},
            "JUV035000": {"name": "School & Education", "keywords": ["school stories"]},
            "JUV037000": {"name": "Science Fiction", "keywords": ["science fiction for children"]},
            "JUV039000": {"name": "Social Themes", "keywords": ["social themes children"]},
        }
    },
    "JNF": {
        "name": "JUVENILE NONFICTION",
        "subcategories": {
            "JNF000000": {"name": "General", "keywords": ["nonfiction for children", "educational children"]},
            "JNF007000": {"name": "Biography & Autobiography", "keywords": ["biography for children"]},
            "JNF018000": {"name": "History", "keywords": ["history for children"]},
            "JNF051000": {"name": "Science & Nature", "keywords": ["science for children", "nature for children"]},
        }
    },
    "HUM": {
        "name": "HUMOR",
        "subcategories": {
            "HUM000000": {"name": "General", "keywords": ["humor", "humour", "comedy", "comic", "funny", "wit", "satire", "jest"]},
            "HUM001000": {"name": "Form / Essays", "keywords": ["humorous essays"]},
            "HUM003000": {"name": "Form / Limericks & Nonsense Verse", "keywords": ["limerick", "nonsense", "lear"]},
            "HUM004000": {"name": "Form / Parodies", "keywords": ["parody", "burlesque"]},
            "HUM007000": {"name": "Topic / Political", "keywords": ["political humor", "political satire"]},
        }
    },
    "CKB": {
        "name": "COOKING",
        "subcategories": {
            "CKB000000": {"name": "General", "keywords": ["cooking", "cookbook", "recipe", "cookery", "cuisine"]},
            "CKB070000": {"name": "Regional & Ethnic", "keywords": ["regional cooking", "ethnic cuisine"]},
            "CKB101000": {"name": "History", "keywords": ["culinary history", "food history"]},
        }
    },
    "MUS": {
        "name": "MUSIC",
        "subcategories": {
            "MUS000000": {"name": "General", "keywords": ["music", "musical"]},
            "MUS006000": {"name": "Classical", "keywords": ["classical music", "symphony", "opera", "orchestra"]},
            "MUS015000": {"name": "History & Criticism", "keywords": ["music history"]},
            "MUS020000": {"name": "Religious", "keywords": ["religious music", "hymn", "sacred music"]},
        }
    },
    "ART": {
        "name": "ART",
        "subcategories": {
            "ART000000": {"name": "General", "keywords": ["art", "artist", "artistic"]},
            "ART009000": {"name": "Criticism & Theory", "keywords": ["art criticism", "art theory"]},
            "ART015000": {"name": "History", "keywords": ["art history"]},
            "ART016000": {"name": "History / Ancient & Classical", "keywords": ["ancient art", "classical art"]},
            "ART016020": {"name": "History / Medieval", "keywords": ["medieval art"]},
            "ART016030": {"name": "History / Renaissance", "keywords": ["renaissance art"]},
        }
    },
    "PER": {
        "name": "PERFORMING ARTS",
        "subcategories": {
            "PER000000": {"name": "General", "keywords": ["performing arts"]},
            "PER005000": {"name": "Dance", "keywords": ["dance", "ballet", "dancing"]},
            "PER008000": {"name": "Film", "keywords": ["film", "cinema", "movie"]},
            "PER017000": {"name": "Theater / History & Criticism", "keywords": ["theater history", "theatrical"]},
        }
    },
    "MED": {
        "name": "MEDICAL",
        "subcategories": {
            "MED000000": {"name": "General", "keywords": ["medical", "medicine", "physician", "doctor"]},
            "MED039000": {"name": "History", "keywords": ["medical history", "history of medicine"]},
            "MED058000": {"name": "Nursing", "keywords": ["nursing", "nurse"]},
        }
    },
    "TEC": {
        "name": "TECHNOLOGY & ENGINEERING",
        "subcategories": {
            "TEC000000": {"name": "General", "keywords": ["technology", "engineering", "technical"]},
            "TEC009000": {"name": "Civil Engineering", "keywords": ["civil engineering", "bridge", "construction"]},
            "TEC014000": {"name": "Industrial Engineering", "keywords": ["industrial", "manufacturing", "factory"]},
            "TEC025000": {"name": "Mining", "keywords": ["mining", "mine", "coal"]},
            "TEC031000": {"name": "Electricity", "keywords": ["electricity", "electrical", "telegraph"]},
            "TEC051000": {"name": "Military Science", "keywords": ["military technology", "weapons"]},
            "TEC060000": {"name": "Marine & Naval", "keywords": ["marine engineering", "ship building", "naval architecture"]},
        }
    },
    "TRA": {
        "name": "TRANSPORTATION",
        "subcategories": {
            "TRA000000": {"name": "General", "keywords": ["transportation", "transport"]},
            "TRA001000": {"name": "Automotive", "keywords": ["automobile", "car", "motor vehicle"]},
            "TRA002000": {"name": "Aviation", "keywords": ["aviation", "airplane", "aircraft", "flying"]},
            "TRA006000": {"name": "Ships & Shipbuilding", "keywords": ["ship", "shipbuilding", "vessel", "boat", "yacht", "sailing"]},
            "TRA004000": {"name": "Railroads", "keywords": ["railroad", "railway", "train", "locomotive"]},
        }
    },
    "LAW": {
        "name": "LAW",
        "subcategories": {
            "LAW000000": {"name": "General", "keywords": ["law", "legal", "jurisprudence"]},
            "LAW034000": {"name": "Constitutional", "keywords": ["constitutional", "constitution"]},
            "LAW051000": {"name": "International", "keywords": ["international law"]},
            "LAW060000": {"name": "Legal History", "keywords": ["legal history"]},
        }
    },
    "EDU": {
        "name": "EDUCATION",
        "subcategories": {
            "EDU000000": {"name": "General", "keywords": ["education", "educational", "school", "teaching", "learning"]},
            "EDU016000": {"name": "Higher", "keywords": ["university", "college", "higher education"]},
            "EDU029000": {"name": "Teaching Methods & Materials", "keywords": ["teaching methods", "pedagogy"]},
        }
    },
    "SEL": {
        "name": "SELF-HELP",
        "subcategories": {
            "SEL000000": {"name": "General", "keywords": ["self-help", "self-improvement", "self-culture"]},
            "SEL021000": {"name": "Motivational & Inspirational", "keywords": ["motivation", "inspiration", "success"]},
            "SEL027000": {"name": "Personal Growth", "keywords": ["personal growth", "character building"]},
        }
    },
    "FAM": {
        "name": "FAMILY & RELATIONSHIPS",
        "subcategories": {
            "FAM000000": {"name": "General", "keywords": ["family", "relationships", "marriage", "parenting"]},
            "FAM013000": {"name": "Marriage & Long-Term Relationships", "keywords": ["marriage", "husband", "wife"]},
            "FAM034000": {"name": "Parenting", "keywords": ["parenting", "child-rearing", "mother", "father"]},
        }
    },
    "GAR": {
        "name": "GARDENING",
        "subcategories": {
            "GAR000000": {"name": "General", "keywords": ["gardening", "garden", "horticulture"]},
            "GAR004000": {"name": "Flowers", "keywords": ["flower gardening", "flower cultivation"]},
            "GAR024000": {"name": "Vegetables", "keywords": ["vegetable gardening"]},
        }
    },
    "SPO": {
        "name": "SPORTS & RECREATION",
        "subcategories": {
            "SPO000000": {"name": "General", "keywords": ["sport", "sports", "athletic", "recreation"]},
            "SPO003000": {"name": "Baseball", "keywords": ["baseball"]},
            "SPO015000": {"name": "Football", "keywords": ["football"]},
            "SPO016000": {"name": "Golf", "keywords": ["golf"]},
            "SPO022000": {"name": "Hunting", "keywords": ["hunting", "hunt", "game"]},
            "SPO014000": {"name": "Fishing", "keywords": ["fishing", "angling", "fish"]},
            "SPO019000": {"name": "Horses / General", "keywords": ["equestrian", "horseback"]},
            "SPO029000": {"name": "Outdoor Skills", "keywords": ["camping", "outdoor", "wilderness"]},
            "SPO044000": {"name": "Water Sports", "keywords": ["swimming", "boating", "yachting", "sailing"]},
        }
    },
    "OCC": {
        "name": "BODY, MIND & SPIRIT",
        "subcategories": {
            "OCC000000": {"name": "General", "keywords": ["occult", "esoteric", "paranormal"]},
            "OCC008000": {"name": "Dreams", "keywords": ["dream", "dreams"]},
            "OCC012000": {"name": "Prophecies", "keywords": ["prophecy", "prophetic"]},
            "OCC016000": {"name": "Spiritualism", "keywords": ["spiritualism", "spirit", "medium"]},
            "OCC022000": {"name": "Witchcraft", "keywords": ["witchcraft", "witch"]},
            "OCC026000": {"name": "Parapsychology", "keywords": ["parapsychology", "psychic", "telepathy"]},
        }
    },
    "TRU": {
        "name": "TRUE CRIME",
        "subcategories": {
            "TRU000000": {"name": "General", "keywords": ["true crime", "criminal case", "murder case"]},
            "TRU002000": {"name": "Murder", "keywords": ["murder", "homicide"]},
        }
    },
    "ANT": {
        "name": "ANTIQUES & COLLECTIBLES",
        "subcategories": {
            "ANT000000": {"name": "General", "keywords": ["antiques", "collectibles", "collecting"]},
        }
    },
    "REF": {
        "name": "REFERENCE",
        "subcategories": {
            "REF000000": {"name": "General", "keywords": ["reference", "handbook", "manual", "guide"]},
            "REF007000": {"name": "Encyclopedias", "keywords": ["encyclopedia", "encyclopaedia"]},
            "REF008000": {"name": "Etiquette", "keywords": ["etiquette", "manners", "conduct"]},
            "REF010000": {"name": "Genealogy & Heraldry", "keywords": ["genealogy", "heraldry", "ancestry", "family history"]},
            "REF025000": {"name": "Trivia", "keywords": ["trivia", "curiosities"]},
        }
    },
    "LAN": {
        "name": "LANGUAGE ARTS & DISCIPLINES",
        "subcategories": {
            "LAN000000": {"name": "General", "keywords": ["language", "linguistics"]},
            "LAN004000": {"name": "Communication Studies", "keywords": ["communication", "rhetoric"]},
            "LAN009000": {"name": "Grammar & Punctuation", "keywords": ["grammar", "punctuation", "syntax"]},
            "LAN015000": {"name": "Journalism", "keywords": ["journalism", "press", "newspaper"]},
            "LAN016000": {"name": "Library & Information Science", "keywords": ["library", "bibliography"]},
            "LAN018000": {"name": "Public Speaking", "keywords": ["oratory", "public speaking", "elocution"]},
            "LAN020000": {"name": "Rhetoric", "keywords": ["rhetoric", "composition"]},
            "LAN026000": {"name": "Writing / General", "keywords": ["writing", "authorship"]},
        }
    },
    "FOR": {
        "name": "FOREIGN LANGUAGE STUDY",
        "subcategories": {
            "FOR000000": {"name": "General", "keywords": ["language study", "foreign language"]},
            "FOR008000": {"name": "French", "keywords": ["french language"]},
            "FOR009000": {"name": "German", "keywords": ["german language"]},
            "FOR011000": {"name": "Greek", "keywords": ["greek language"]},
            "FOR015000": {"name": "Italian", "keywords": ["italian language"]},
            "FOR017000": {"name": "Latin", "keywords": ["latin language"]},
            "FOR021000": {"name": "Spanish", "keywords": ["spanish language"]},
        }
    },
}


@dataclass
class BISACClassification:
    """
    Classification result for a single book.

    Supports dual-method classification with separate scores for:
    - Keyword matching (traditional approach)
    - RKHS semantic embedding (kernel-based similarity)
    """
    book_id: str
    title: str
    publication_year: Optional[int]
    primary_bisac: str  # Full code like HIS021030
    primary_path: str   # Human readable like "HISTORY / Military / Naval"
    secondary_bisac: Optional[str] = None
    secondary_path: Optional[str] = None
    confidence: float = 0.0
    matched_keywords: List[str] = field(default_factory=list)
    # Dual-method scores
    keyword_score: float = 0.0       # Score from keyword matching
    rkhs_score: float = 0.0          # Score from RKHS semantic similarity
    method_used: str = "keyword"     # "keyword", "rkhs", or "dual"
    kernel_type: str = "cosine"      # Kernel used for RKHS method


class BISACClassifier:
    """
    Dual-method BISAC classifier combining keyword matching and RKHS kernels.

    Methods:
        classify_by_keywords: Traditional keyword matching
        classify_by_rkhs: Semantic similarity via RKHS kernels
        classify_book: Combined dual-method classification
    """

    def __init__(self, data_dir: Path = DATA_DIR,
                 method: str = "dual",
                 kernel_type: str = "cosine",
                 keyword_weight: float = 0.6,
                 rkhs_weight: float = 0.4):
        """
        Initialize dual-method classifier.

        Args:
            data_dir: Path to PG-19 data
            method: Classification method - "keyword", "rkhs", or "dual"
            kernel_type: Kernel for RKHS method - "cosine", "rbf", or "composite"
            keyword_weight: Weight for keyword score in dual mode (default 0.6)
            rkhs_weight: Weight for RKHS score in dual mode (default 0.4)
        """
        self.data_dir = data_dir
        self.hierarchy = BISAC_HIERARCHY
        self.method = method
        self.kernel_type = kernel_type
        self.keyword_weight = keyword_weight
        self.rkhs_weight = rkhs_weight

        # Build keyword index
        self._build_keyword_index()

        # Build RKHS category prototypes if available
        if RKHS_KERNELS_AVAILABLE and method in ("rkhs", "dual"):
            self._build_category_prototypes()
        else:
            self.category_prototypes = {}

    def _build_keyword_index(self):
        """Build inverted index from keywords to BISAC codes."""
        self.keyword_to_codes: Dict[str, List[Tuple[str, str, int]]] = defaultdict(list)

        for prefix, category in self.hierarchy.items():
            cat_name = category["name"]
            for code, subcat in category.get("subcategories", {}).items():
                subcat_name = subcat["name"]
                path = f"{cat_name} / {subcat_name}"

                # Index subcategory keywords
                for kw in subcat.get("keywords", []):
                    self.keyword_to_codes[kw.lower()].append((code, path, 2))

                # Index sub-subcategory keywords
                for subcode, subsub in subcat.get("sub", {}).items():
                    subsub_name = subsub["name"]
                    full_path = f"{cat_name} / {subcat_name} / {subsub_name}"
                    for kw in subsub.get("keywords", []):
                        self.keyword_to_codes[kw.lower()].append((subcode, full_path, 3))

        logger.info(f"Built keyword index with {len(self.keyword_to_codes)} terms")

    def _build_category_prototypes(self):
        """
        Build RKHS category prototype embeddings.

        Each category gets a prototype vector computed from its keywords.
        Uses TF-IDF-style embedding for kernel-based similarity computation.
        """
        self.category_prototypes: Dict[str, Tuple[np.ndarray, str]] = {}

        # Build vocabulary from all keywords
        all_keywords = list(self.keyword_to_codes.keys())
        self.vocab = {kw: i for i, kw in enumerate(sorted(set(all_keywords)))}
        self.vocab_size = len(self.vocab)

        logger.info(f"Building RKHS category prototypes (vocab size: {self.vocab_size})")

        # Create prototype for each category
        for prefix, category in self.hierarchy.items():
            cat_name = category["name"]

            for code, subcat in category.get("subcategories", {}).items():
                subcat_name = subcat["name"]
                path = f"{cat_name} / {subcat_name}"

                # Collect keywords for this category
                keywords = list(subcat.get("keywords", []))

                # Include sub-subcategory keywords
                for subcode, subsub in subcat.get("sub", {}).items():
                    keywords.extend(subsub.get("keywords", []))
                    subsub_path = f"{cat_name} / {subcat_name} / {subsub['name']}"

                    # Create prototype for sub-subcategory
                    sub_keywords = list(subsub.get("keywords", []))
                    if sub_keywords:
                        sub_embedding = self._keywords_to_embedding(sub_keywords)
                        self.category_prototypes[subcode] = (sub_embedding, subsub_path)

                # Create prototype for subcategory
                if keywords:
                    embedding = self._keywords_to_embedding(keywords)
                    self.category_prototypes[code] = (embedding, path)

        logger.info(f"Built {len(self.category_prototypes)} category prototypes for RKHS")

    def _keywords_to_embedding(self, keywords: List[str]) -> np.ndarray:
        """
        Convert keywords to a TF-IDF-style embedding vector.

        Creates a sparse representation comparable via RKHS kernels.
        """
        embedding = np.zeros(self.vocab_size)

        for kw in keywords:
            kw_lower = kw.lower()
            if kw_lower in self.vocab:
                embedding[self.vocab[kw_lower]] += 1.0

            # Also add word parts for partial matching
            for word in kw_lower.split():
                if word in self.vocab and word != kw_lower:
                    embedding[self.vocab[word]] += 0.5

        # Normalize to unit vector (critical for cosine kernel)
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        return embedding

    def _text_to_embedding(self, text: str) -> np.ndarray:
        """
        Convert text to embedding vector for RKHS comparison.

        Uses the same vocabulary as category prototypes for compatibility.
        """
        if not hasattr(self, 'vocab_size') or self.vocab_size == 0:
            return np.zeros(100)  # Fallback

        embedding = np.zeros(self.vocab_size)
        text_lower = text.lower()

        # Match keywords in text
        for kw, idx in self.vocab.items():
            if kw in text_lower:
                # Weight by position (title keywords more important)
                weight = 2.0 if kw in text_lower[:100] else 1.0
                embedding[idx] += weight

        # Normalize
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        return embedding

    def classify_by_rkhs(self, title: str, content_text: str = "",
                         top_k: int = 5) -> List[Tuple[str, str, float, str]]:
        """
        Classify using RKHS kernel-based semantic similarity.

        Computes kernel similarity between the book's embedding and
        all category prototype embeddings.

        Args:
            title: Book title
            content_text: Optional content text
            top_k: Number of top matches to return

        Returns:
            List of (code, path, score, kernel_type) tuples
        """
        if not self.category_prototypes:
            logger.warning("No category prototypes - RKHS classification unavailable")
            return []

        # Get book embedding
        combined_text = title + " " + content_text[:2000]
        book_embedding = self._text_to_embedding(combined_text)

        # Compute similarity to each category prototype
        scores = []
        for code, (proto_embedding, path) in self.category_prototypes.items():
            # Compute kernel similarity based on configured kernel type
            if self.kernel_type == "cosine":
                similarity = float(cosine_kernel(book_embedding, proto_embedding))
            elif self.kernel_type == "rbf":
                # RBF with auto-tuned gamma
                gamma = 1.0 / len(book_embedding)
                similarity = float(rbf_kernel(book_embedding, proto_embedding, gamma=gamma))
            elif self.kernel_type == "composite":
                # Weighted combination: 0.7 cosine + 0.3 RBF
                cos_sim = cosine_kernel(book_embedding, proto_embedding)
                gamma = 1.0 / len(book_embedding)
                rbf_sim = rbf_kernel(book_embedding, proto_embedding, gamma=gamma)
                similarity = float(0.7 * cos_sim + 0.3 * rbf_sim)
            else:
                similarity = float(cosine_kernel(book_embedding, proto_embedding))

            scores.append((code, path, similarity, self.kernel_type))

        # Sort by score descending
        scores.sort(key=lambda x: x[2], reverse=True)
        return scores[:top_k]

    def _get_code_path(self, code: str) -> str:
        """Get human-readable path for a BISAC code."""
        prefix = code[:3]
        if prefix not in self.hierarchy:
            return f"UNKNOWN / {code}"

        cat = self.hierarchy[prefix]
        cat_name = cat["name"]

        for subcode, subcat in cat.get("subcategories", {}).items():
            if subcode == code:
                return f"{cat_name} / {subcat['name']}"

            for subsubcode, subsub in subcat.get("sub", {}).items():
                if subsubcode == code:
                    return f"{cat_name} / {subcat['name']} / {subsub['name']}"

        return f"{cat_name} / General"

    def classify_by_keywords(self, title: str, content_text: str = "") -> List[Tuple[str, str, float, List[str]]]:
        """
        Classify based on keyword matching.
        Returns list of (code, path, score, matched_keywords) tuples.
        """
        # Combine title and content for matching
        text = (title + " " + content_text).lower()

        # Track matches by code
        code_scores: Dict[str, Tuple[float, List[str]]] = defaultdict(lambda: (0.0, []))

        for keyword, code_list in self.keyword_to_codes.items():
            # Check for keyword in text
            if keyword in text:
                # Prefer title matches
                multiplier = 3.0 if keyword in title.lower() else 1.0

                for code, path, depth in code_list:
                    # Deeper (more specific) matches score higher
                    score = multiplier * depth
                    current_score, current_keywords = code_scores[code]
                    code_scores[code] = (current_score + score, current_keywords + [keyword])

        # Sort by score
        results = []
        for code, (score, keywords) in code_scores.items():
            path = self._get_code_path(code)
            results.append((code, path, score, keywords))

        results.sort(key=lambda x: x[2], reverse=True)
        return results[:5]  # Top 5

    def classify_book(self, book_id: str, title: str, content_text: str = "",
                      publication_year: Optional[int] = None) -> BISACClassification:
        """
        Classify a single book using the configured method.

        Methods:
        - "keyword": Traditional keyword matching only
        - "rkhs": RKHS kernel-based semantic similarity only
        - "dual": Weighted combination of both methods (default)

        Returns:
            BISACClassification with dual-method scores
        """
        keyword_matches = []
        rkhs_matches = []
        keyword_score = 0.0
        rkhs_score = 0.0

        # Get keyword-based classification
        if self.method in ("keyword", "dual"):
            keyword_matches = self.classify_by_keywords(title, content_text)

        # Get RKHS-based classification
        if self.method in ("rkhs", "dual") and self.category_prototypes:
            rkhs_matches = self.classify_by_rkhs(title, content_text)

        # Determine primary classification based on method
        if self.method == "keyword":
            if keyword_matches:
                primary_code, primary_path, kw_score, keywords = keyword_matches[0]
                secondary = keyword_matches[1] if len(keyword_matches) > 1 else (None, None, 0, [])
                keyword_score = kw_score
                confidence = min(kw_score / 10.0, 1.0)
            else:
                return self._default_classification(book_id, title, publication_year)

        elif self.method == "rkhs":
            if rkhs_matches:
                primary_code, primary_path, rkhs_sim, kernel_used = rkhs_matches[0]
                secondary_match = rkhs_matches[1] if len(rkhs_matches) > 1 else (None, None, 0, "")
                rkhs_score = rkhs_sim
                confidence = rkhs_sim  # RKHS scores are already 0-1
                keywords = []
                secondary = (secondary_match[0], secondary_match[1], secondary_match[2], [])
            else:
                return self._default_classification(book_id, title, publication_year)

        else:  # dual method
            # Combine scores from both methods
            combined_scores: Dict[str, Dict[str, Any]] = {}

            # Add keyword scores
            for code, path, kw_score, kws in keyword_matches:
                if code not in combined_scores:
                    combined_scores[code] = {
                        "path": path,
                        "keyword_score": 0.0,
                        "rkhs_score": 0.0,
                        "keywords": []
                    }
                combined_scores[code]["keyword_score"] = min(kw_score / 10.0, 1.0)
                combined_scores[code]["keywords"] = kws

            # Add RKHS scores
            for code, path, rkhs_sim, kernel_used in rkhs_matches:
                if code not in combined_scores:
                    combined_scores[code] = {
                        "path": path,
                        "keyword_score": 0.0,
                        "rkhs_score": 0.0,
                        "keywords": []
                    }
                combined_scores[code]["rkhs_score"] = rkhs_sim

            # Compute weighted combined score
            ranked = []
            for code, data in combined_scores.items():
                combined = (
                    self.keyword_weight * data["keyword_score"] +
                    self.rkhs_weight * data["rkhs_score"]
                )
                ranked.append((code, data["path"], combined, data["keyword_score"],
                              data["rkhs_score"], data["keywords"]))

            ranked.sort(key=lambda x: x[2], reverse=True)

            if ranked:
                primary_code, primary_path, confidence, keyword_score, rkhs_score, keywords = ranked[0]
                if len(ranked) > 1:
                    secondary = (ranked[1][0], ranked[1][1], ranked[1][2], ranked[1][5])
                else:
                    secondary = (None, None, 0, [])
            else:
                return self._default_classification(book_id, title, publication_year)

        return BISACClassification(
            book_id=book_id,
            title=title,
            publication_year=publication_year,
            primary_bisac=primary_code,
            primary_path=primary_path,
            secondary_bisac=secondary[0] if secondary[0] else None,
            secondary_path=secondary[1] if secondary[1] else None,
            confidence=confidence,
            matched_keywords=keywords if 'keywords' in dir() else [],
            keyword_score=keyword_score,
            rkhs_score=rkhs_score,
            method_used=self.method,
            kernel_type=self.kernel_type
        )

    def _default_classification(self, book_id: str, title: str,
                                publication_year: Optional[int]) -> BISACClassification:
        """Assign default classification when no keywords match."""
        title_lower = title.lower()

        # Simple heuristics for common patterns
        if any(x in title_lower for x in ["vol.", "volume", "magazine", "journal", "monthly", "weekly"]):
            return BISACClassification(book_id, title, publication_year,
                                       "LIT000000", "LITERARY COLLECTIONS / General", confidence=0.3)
        elif any(x in title_lower for x in ["poem", "verse", "sonnet", "ode"]):
            return BISACClassification(book_id, title, publication_year,
                                       "POE000000", "POETRY / General", confidence=0.3)
        elif any(x in title_lower for x in ["play", "tragedy", "comedy", "act "]):
            return BISACClassification(book_id, title, publication_year,
                                       "DRA000000", "DRAMA / General", confidence=0.3)
        elif any(x in title_lower for x in ["tale", "story", "novel", "romance"]):
            return BISACClassification(book_id, title, publication_year,
                                       "FIC000000", "FICTION / General", confidence=0.3)
        else:
            return BISACClassification(book_id, title, publication_year,
                                       "LIT000000", "LITERARY COLLECTIONS / General", confidence=0.1)

    def classify_corpus(self, max_books: Optional[int] = None) -> List[BISACClassification]:
        """Classify all books in the PG-19 corpus."""
        shards = sorted(self.data_dir.glob("pg19_universe_shard_*.json"))

        if not shards:
            logger.error(f"No shards found in {self.data_dir}")
            return []

        logger.info(f"Classifying books from {len(shards)} shards...")

        classifications = []
        seen_books = set()

        for shard_path in shards:
            with open(shard_path) as f:
                shard = json.load(f)

            for node_id, node in shard['nodes'].items():
                # Only process first chunk of each book
                if node['metadata'].get('chunk_index') != 0:
                    continue

                parts = node_id.rsplit('_chunk', 1)
                if len(parts) != 2:
                    continue
                book_id = parts[0]

                if book_id in seen_books:
                    continue
                seen_books.add(book_id)

                if max_books and len(classifications) >= max_books:
                    break

                content = node['content']
                title = content.get('title', 'Unknown')
                text_sample = content.get('text', '')[:2000]  # First 2000 chars
                year = node['metadata'].get('publication_date')

                classification = self.classify_book(book_id, title, text_sample, year)
                classifications.append(classification)

            if max_books and len(classifications) >= max_books:
                break

            if len(classifications) % 5000 == 0:
                logger.info(f"  Classified {len(classifications)} books...")

        logger.info(f"Classified {len(classifications)} books total")
        return classifications


def generate_hierarchical_report(classifications: List[BISACClassification]) -> Dict:
    """Generate hierarchical report matching BISAC structure."""

    # Build hierarchy
    hierarchy: Dict[str, Dict] = {}

    for cls in classifications:
        path_parts = cls.primary_path.split(" / ")

        level1 = path_parts[0] if len(path_parts) > 0 else "UNKNOWN"
        level2 = path_parts[1] if len(path_parts) > 1 else "General"
        level3 = path_parts[2] if len(path_parts) > 2 else None

        if level1 not in hierarchy:
            hierarchy[level1] = {"_count": 0, "_books": [], "subcategories": {}}

        hierarchy[level1]["_count"] += 1

        if level2 not in hierarchy[level1]["subcategories"]:
            hierarchy[level1]["subcategories"][level2] = {"_count": 0, "_books": [], "subcategories": {}}

        hierarchy[level1]["subcategories"][level2]["_count"] += 1

        if level3:
            if level3 not in hierarchy[level1]["subcategories"][level2]["subcategories"]:
                hierarchy[level1]["subcategories"][level2]["subcategories"][level3] = {"_count": 0, "_books": []}
            hierarchy[level1]["subcategories"][level2]["subcategories"][level3]["_count"] += 1
            hierarchy[level1]["subcategories"][level2]["subcategories"][level3]["_books"].append({
                "title": cls.title[:60],
                "year": cls.publication_year,
                "confidence": round(cls.confidence, 2)
            })
        else:
            hierarchy[level1]["subcategories"][level2]["_books"].append({
                "title": cls.title[:60],
                "year": cls.publication_year,
                "confidence": round(cls.confidence, 2)
            })

    return hierarchy


def print_hierarchical_report(hierarchy: Dict, max_books_per_category: int = 5):
    """Print the hierarchical report in a readable format."""

    print("\n" + "=" * 80)
    print("PG-19 BISAC CLASSIFICATION REPORT")
    print("=" * 80)

    # Sort by count
    sorted_l1 = sorted(hierarchy.items(), key=lambda x: x[1]["_count"], reverse=True)

    for level1_name, level1_data in sorted_l1:
        print(f"\n{'=' * 80}")
        print(f"{level1_name} ({level1_data['_count']:,} books)")
        print("=" * 80)

        sorted_l2 = sorted(level1_data["subcategories"].items(),
                          key=lambda x: x[1]["_count"], reverse=True)

        for level2_name, level2_data in sorted_l2:
            if level2_data["_count"] == 0:
                continue

            print(f"\n  {level1_name} / {level2_name} ({level2_data['_count']:,} books)")
            print("  " + "-" * 60)

            # Show subcategories if any
            if level2_data["subcategories"]:
                sorted_l3 = sorted(level2_data["subcategories"].items(),
                                  key=lambda x: x[1]["_count"], reverse=True)

                for level3_name, level3_data in sorted_l3:
                    if level3_data["_count"] == 0:
                        continue

                    print(f"\n    {level1_name} / {level2_name} / {level3_name} ({level3_data['_count']} books)")

                    # Sample books
                    for book in level3_data["_books"][:max_books_per_category]:
                        year_str = f" ({book['year']})" if book['year'] else ""
                        print(f"      - {book['title']}{year_str}")
                    if len(level3_data["_books"]) > max_books_per_category:
                        print(f"      ... and {len(level3_data['_books']) - max_books_per_category} more")

            # Show direct books (not in subcategories)
            if level2_data["_books"]:
                for book in level2_data["_books"][:max_books_per_category]:
                    year_str = f" ({book['year']})" if book['year'] else ""
                    print(f"    - {book['title']}{year_str}")
                if len(level2_data["_books"]) > max_books_per_category:
                    print(f"    ... and {len(level2_data['_books']) - max_books_per_category} more")


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Dual-Method PG-19 BISAC Classifier (Keyword + RKHS Kernels)"
    )
    parser.add_argument("--classify", action="store_true", help="Run classification")
    parser.add_argument("--report", action="store_true", help="Generate and print report")
    parser.add_argument("--export", type=str, help="Export classification to JSON file")
    parser.add_argument("--max-books", type=int, help="Maximum books to classify")
    parser.add_argument("--max-per-category", type=int, default=5,
                       help="Max sample books per category in report")

    # Dual-method options
    parser.add_argument("--method", type=str, default="dual",
                       choices=["keyword", "rkhs", "dual"],
                       help="Classification method: keyword, rkhs, or dual (default)")
    parser.add_argument("--kernel", type=str, default="cosine",
                       choices=["cosine", "rbf", "composite"],
                       help="Kernel type for RKHS method (default: cosine)")
    parser.add_argument("--keyword-weight", type=float, default=0.6,
                       help="Weight for keyword score in dual mode (default: 0.6)")
    parser.add_argument("--rkhs-weight", type=float, default=0.4,
                       help="Weight for RKHS score in dual mode (default: 0.4)")

    args = parser.parse_args()

    # Initialize classifier with dual-method options
    classifier = BISACClassifier(
        method=args.method,
        kernel_type=args.kernel,
        keyword_weight=args.keyword_weight,
        rkhs_weight=args.rkhs_weight
    )

    if args.classify or args.report or args.export:
        # Check for cached classification
        cache_suffix = f"_{args.method}" if args.method != "keyword" else ""
        cache_path = DATA_DIR / f"pg19_bisac_classification{cache_suffix}.json"

        if cache_path.exists() and not args.classify:
            logger.info(f"Loading cached classification from {cache_path}")
            with open(cache_path) as f:
                data = json.load(f)
                classifications = [BISACClassification(**c) for c in data["classifications"]]
        else:
            logger.info(f"Running {args.method} classification with {args.kernel} kernel...")
            classifications = classifier.classify_corpus(max_books=args.max_books)

            # Cache results with dual-method scores
            logger.info(f"Caching classification to {cache_path}")
            with open(cache_path, 'w') as f:
                json.dump({
                    "method": args.method,
                    "kernel_type": args.kernel,
                    "keyword_weight": args.keyword_weight,
                    "rkhs_weight": args.rkhs_weight,
                    "classifications": [
                        {
                            "book_id": c.book_id,
                            "title": c.title,
                            "publication_year": c.publication_year,
                            "primary_bisac": c.primary_bisac,
                            "primary_path": c.primary_path,
                            "secondary_bisac": c.secondary_bisac,
                            "secondary_path": c.secondary_path,
                            "confidence": c.confidence,
                            "matched_keywords": c.matched_keywords,
                            "keyword_score": c.keyword_score,
                            "rkhs_score": c.rkhs_score,
                            "method_used": c.method_used,
                            "kernel_type": c.kernel_type
                        }
                        for c in classifications
                    ]
                }, f, indent=2)

        if args.report:
            hierarchy = generate_hierarchical_report(classifications)
            print_hierarchical_report(hierarchy, max_books_per_category=args.max_per_category)

        if args.export:
            hierarchy = generate_hierarchical_report(classifications)
            with open(args.export, 'w') as f:
                json.dump(hierarchy, f, indent=2)
            logger.info(f"Exported hierarchy to {args.export}")

    else:
        parser.print_help()
        print("\n" + "=" * 60)
        print("DUAL-METHOD CLASSIFICATION")
        print("=" * 60)
        print("This classifier combines two approaches:")
        print("  1. KEYWORD: Traditional keyword matching")
        print("  2. RKHS: Semantic similarity via kernel functions")
        print("\nKernel types for RKHS:")
        print("  - cosine: Measures semantic angle (default)")
        print("  - rbf: Gaussian kernel with tunable bandwidth")
        print("  - composite: 70% cosine + 30% RBF")
        print("\nExample usage:")
        print("  python pg19_bisac_classifier.py --classify --method dual")
        print("  python pg19_bisac_classifier.py --classify --method rkhs --kernel rbf")
        print("=" * 60)


if __name__ == "__main__":
    main()
