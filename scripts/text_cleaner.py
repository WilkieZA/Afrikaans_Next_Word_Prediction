#!/usr/bin/env python3
"""
Comprehensive Text Cleaner for Afrikaans Corpus
================================================

Author: Louis Wilkinson (25948873)
BDatSci Research Project 2025

This script provides a comprehensive cleaning pipeline for Afrikaans text. It performs:

1. Initial punctuation and quote cleanup
2. Lowercasing
3. Spacing normalization around punctuation
4. Bullet point removal
5. Character filtering (Afrikaans-friendly only)
6. Unicode normalization
7. URL, email, and phone number removal
8. List marker removal
9. Decimal number removal
10. Deduplication

Usage:
    python text_cleaner.py input_file.txt output_file.txt
"""

import argparse
import re
import sys
import unicodedata
from typing import Set


class AfrikaansTextCleaner:
    def __init__(self):
        self._compile_patterns()
        self.seen_lines: Set[str] = set()
        self.debug_printed = False  # Only print debug once

    def _compile_patterns(self):
        # ---------- From data_cleaning.py ----------
        # Punctuation characters we normalise spacing around
        PUNCTS = r",\.;:!\?%"
        self.space_before_punct = re.compile(rf"\s+([{PUNCTS}])")
        self.double_spaces = re.compile(r" {2,}")

        # Brace spacing patterns
        self.space_after_open_brace = re.compile(r"([\(\[\{])\s+")
        self.space_before_close_brace = re.compile(r"\s+([\)\]\}])")
        self.no_space_before_open = re.compile(r"(\S)([\(\[\{])")
        self.no_space_after_close = re.compile(r"([\)\]\}])(\S)")

        # Leading junk at start of line
        self.leading_junk = re.compile(r'^[\s"\'""''«»\(\)\[\]\{\}\-–—.,;:!?]+')
        self.trailing_spaces = re.compile(r"\s+$")

        # Punctuation cleanup
        self.multi_same_punct = re.compile(r"([,;:!?%])\1+")
        self.multi_dots = re.compile(r"\.{2,}")
        self.end_punct_runs = re.compile(r"([,;:!?%])([,;:!?%])+")
        self.ellipsis_plus_period = re.compile(r"\.\.\.\s*\.")
        self.double_commas = re.compile(r",,")
        self.double_periods = re.compile(r"\.\.")

        # Quote removal
        QUOTE_CHARS = """„‟«»‹›„"″〞〝❝❞＂"""
        SINGLE_QUOTES = "''‚‛"
        self.remove_all_double_quotes = re.compile("[" + re.escape('"' + QUOTE_CHARS) + "]")
        self.remove_lonely_apostrophes = re.compile(r"(?<!\w)'|'(?!\w)|[" + re.escape(SINGLE_QUOTES) + "]")

        # ---------- From data_cleaning3.py ----------
        self.spaces_before_punct_clean3 = re.compile(r"\s+([,.;:!?%])")
        self.dots_2plus = re.compile(r"\.{2,}")
        self.ellipsis_plus_period_clean3 = re.compile(r"\.\.\.\s*\.")

        # ---------- From data_cleaning4.py ----------
        self.ellipsis_triple_need_space = re.compile(r"\.\.\.(?=[^\s\)\]\}.,;:!?%…])")
        self.ellipsis_char_need_space = re.compile(r"…(?=[^\s\)\]\}.,;:!?%…])")
        self.ellipsis_triple_multi_space = re.compile(r"\.\.\.\s{2,}")
        self.ellipsis_char_multi_space = re.compile(r"…\s{2,}")
        self.punct_need_space = re.compile(r"([,.;:!?%])(?=[^\s\)\]\}.,;:!?%…])")
        self.punct_multi_space = re.compile(r"([,.;:!?%])\s{2,}")
        self.leading_punct_or_space = re.compile(r'^[\s"\'""''«»\(\)\[\]\{\}\-–—.,;:!?%…]+')

        # ---------- From data_cleaning5.py ----------
        # Extended leading cleanup including bullets
        self.leading_punct_or_space_bullets = re.compile(
            r'^[\s"\'""''«»\(\)\[\]\{\}\-–—.,;:!?%…\*•·▪●◦]+'
        )

        # ---------- From data_cleaning6.py ----------
        # Bullet/separator glyphs
        BULLETS = "•·∙⋅◦▪▫●○★☆♦*"
        self.bullets_anywhere = re.compile(rf"\s*[{re.escape(BULLETS)}]+\s*")
        self.multi_space_clean6 = re.compile(r"\s{2,}")

        # ---------- From data_cleaning7.py ----------
        # Character replacements
        self.replacements_clean7 = {
            "\u0149": "'n",   # ŉ -> "'n"
            "\u00AD": "-",    # SOFT HYPHEN -> normal hyphen
            "\uFFFD": "",     # REPLACEMENT CHARACTER -> drop
            "\u200B": "",     # ZERO WIDTH SPACE -> drop
            "\u2009": " ",    # THIN SPACE -> normal space
            "\u00A0": " ",    # NBSP -> normal space
            "\u202F": " ",    # NARROW NBSP -> normal space
            "\uFE0F": "",     # VARIATION SELECTOR-16 -> drop
            "\uFE0E": "",     # VARIATION SELECTOR-15 -> drop
            "\u2019": "'",    # RIGHT SINGLE QUOTATION MARK
            "\u2018": "'",    # LEFT SINGLE QUOTATION MARK
            "\u02BC": "'",    # MODIFIER LETTER APOSTROPHE
            "\u2032": "'",    # PRIME
            "\u201B": "'",    # SINGLE HIGH-REVERSED-9 QUOTATION MARK
        }
        self.repl_regex_clean7 = re.compile("|".join(map(re.escape, sorted(self.replacements_clean7.keys(), key=len, reverse=True))))

        # Allowed punctuation for clean7 (ensure apostrophe is included)
        self.allowed_punct_clean7 = set(r""".,;:!?'"-–—()[]{} /&%#@…<>""")

        # ---------- From data_cleaning8.py ----------
        # Simple character replacements
        self.ellipsis_to_dots = re.compile("\u2026")  # … → ...

        # Smart ñ/ń replacement: standalone → 'n, in words → n
        self.standalone_n_chars = re.compile(r"\b[\u00F1\u0144\u00D1\u0143]\b")  # standalone ñ/ń/Ñ/Ń → 'n
        self.n_chars_in_words = re.compile(r"[\u00F1\u0144\u00D1\u0143]")        # ñ/ń/Ñ/Ń in words → n

        # Allowed Afrikaans letters
        DIAERESIS = "äëïöüÄËÏÖÜ"
        CIRCUMFLEX = "âêîôûÂÊÎÔÛ"
        ACUTE = "áéíóúÁÉÍÓÚ"
        GRAVE = "àèìòùÀÈÌÒÙ"
        self.allowed_letters = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ" + DIAERESIS + CIRCUMFLEX + ACUTE + GRAVE)
        self.allowed_punct_clean8 = set(r""".,;:!?'"-–—()[]{} /&%#@<>""")
        self.control_or_format_cats = {"Cc", "Cf", "Cs", "Co", "Cn"}

        # ---------- From data_cleaning9.py ----------
        self.ellipsis_char_clean9 = re.compile("\u2026")
        self.supersub = re.compile(r"[\u00B2\u00B3\u00B9\u2070-\u209F]+")
        self.n_variants = re.compile(r"[\u00F1\u0144\u00D1\u0143\u0149]")
        self.standalone_n = re.compile(r"(?<=\s)n(?=\s)")
        self.url_simple = re.compile(r"\b(?:https?://|www\.)\S+\b", re.IGNORECASE)
        self.broken_www = re.compile(
            r"""
            \bwww\s*      # 'www' with optional spaces
            \.\s*         # dot (maybe spaced)
            (?:[A-Za-z0-9-]+\s*\.\s*)+  # one or more 'label .'
            [A-Za-z]{2,}\b              # TLD (no trailing dot)
            """,
            re.IGNORECASE | re.VERBOSE,
        )

        # ---------- From data_cleaning10.py ----------
        self.leading_num_item = re.compile(
            r"""^                      # start of line
                \s*                    # optional leading spaces
                \d+                    # one or more digits
                \s*                    # optional spaces
                (?:                    # one of:
                    \.\s*\)\s*         #   "." then ")"
                  | \)\s*\.\s*         #   ")" then "."
                  | [.)]\s*            #   single "." OR ")"
                )
            """,
            re.VERBOSE,
        )

        # ---------- From data_cleaning11.py ----------
        self.leading_num_colon = re.compile(r"^\s*\d+\s*:\s+")
        self.leading_n_space = re.compile(r"^\s*n(\s+)")
        self.parens_number = re.compile(r"\(\s*\d+\s*\)")
        self.phone_zero = re.compile(r"(?<!\d)0(?:[\s\-()]*\d){9}(?!\d)")
        self.phone_plus27 = re.compile(r"(?<!\d)\+27(?:[\s\-()]*\d){9}(?!\d)", re.IGNORECASE)
        self.email_normal = re.compile(
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
            re.IGNORECASE,
        )
        self.email_broken = re.compile(
            r"""
            \b
            [A-Za-z0-9._%+-]+         # local part
            @
            (?:[A-Za-z0-9-]+\s*\.\s*)+ # one or more labels + dot
            [A-Za-z]{2,}               # final TLD
            \b
            """,
            re.IGNORECASE | re.VERBOSE,
        )

        # ---------- From data_cleaning12.py ----------
        self.dots_4plus = re.compile(r"\.{4,}")

        # ---------- From data_cleaning13.py ----------
        # Generic single-letter abbreviations (m. a. w. -> m.a.w.)
        self.abbrev_dots = re.compile(r"(?<=\b[A-Za-z])\.\s+(?=[A-Za-z]\.)")

        # Common Afrikaans abbreviations (handle these BEFORE generic punctuation spacing)
        self.afrikaans_abbrevs = [
            # Multi-letter abbreviations with dots
            (r'm\.\s*a\.\s*w\.', 'm.a.w.'),     # met ander woorde
            (r'd\.\s*w\.\s*s\.', 'd.w.s.'),     # dit wil sê
            (r'a\.\s*g\.\s*v\.', 'a.g.v.'),     # as gevolg van
            (r'n\.\s*a\.\s*v\.', 'n.a.v.'),     # na aanleiding van
            (r'd\.\s*m\.\s*v\.', 'd.m.v.'),     # deur middel van
            (r'i\.\s*p\.\s*v\.', 'i.p.v.'),     # in plaas van
            (r'm\.\s*b\.\s*t\.', 'm.b.t.'),     # met betrekking tot
            (r'o\.\s*a\.', 'o.a.'),             # onder andere

            # Titles and forms of address (preserve space after)
            (r'dr\.\s+', 'dr. '),               # doktor
            (r'prof\.\s+', 'prof. '),           # professor
            (r'mev\.\s+', 'mev. '),             # mevrou
            (r'mnr\.\s+', 'mnr. '),             # meneer
            (r'mej\.\s+', 'mej. '),             # mejuffrou
            (r'ds\.\s+', 'ds. '),               # dominee

            # Common abbreviations (preserve space after)
            (r'bv\.\s+', 'bv. '),               # byvoorbeeld
            (r'nl\.\s+', 'nl. '),               # naamlik
            (r'ens\.\s*', 'ens. '),             # ensovoorts

            # Month abbreviations
            (r'jan\.\s*', 'Jan. '),             # Januarie
            (r'feb\.\s*', 'Feb. '),             # Februarie
            (r'mrt\.\s*', 'Mrt. '),             # Maart
            (r'apr\.\s*', 'Apr. '),             # April
            (r'mei\.\s*', 'Mei. '),             # Mei
            (r'jun\.\s*', 'Jun. '),             # Junie
            (r'jul\.\s*', 'Jul. '),             # Julie
            (r'aug\.\s*', 'Aug. '),             # Augustus
            (r'sep\.\s*', 'Sep. '),             # September
            (r'okt\.\s*', 'Okt. '),             # Oktober
            (r'nov\.\s*', 'Nov. '),             # November
            (r'des\.\s*', 'Des. '),             # Desember
        ]

        # Compile patterns
        self.afrikaans_abbrev_patterns = [(re.compile(pattern, re.IGNORECASE), replacement)
                                         for pattern, replacement in self.afrikaans_abbrevs]

        # Common names to replace with <NAME> placeholder
        self.common_names = [ "John","Mary","Alice","Bob","Michael","Sarah","David","Emma","James", "Jennifer","Robert","Linda","William","Elizabeth","Richard","Patricia", "Joseph","Margaret","Thomas","Susan","Charles","Jessica","Christopher", "Karen","Daniel","Nancy","Matthew","Lisa","Anthony","Betty","Donald", "Dorothy","Mark","Sandra","Paul","Ashley","Steven","Kimberly","Andrew", "Emily","Kenneth","Donna","George","Michelle","Joshua","Carol","Kevin", "Amanda","Brian","Melissa","Edward","Deborah","Catherine", "Liam","Olivia","Noah","Ava","Oliver","Isabella","Elijah","Sophia", "Lucas","Charlotte","Mason","Amelia","Logan","Mia","Ethan","Harper", "Aiden","Evelyn","Jackson","Abigail","Sebastian","Luna","Jack","Ella", "Zoe","Lily","Gabriel","Sofia","Owen","Victoria","Miles","Madison", "Kwame","Aisha","Kofi","Amara","Oluwaseun","Chioma","Babajide", "Folami","Olayinka","Abebi","Chidi","Zainab","Tendai","Thabo", "Adriaan","Andries","Barend","Christiaan","Cornelis","Danie","Dawid", "Dirk","Ernst","Francois","Frederik","Gerhard","Gert","Hendrik", "Herman","Jacques","Jan","Johan","Johannes","Jurgens","Kobus","Louis", "Marthinus","Nicolaas","Petrus","Pieter","Piet","Riaan","Roelof", "Rudolf","Stephanus","Sarel","Theunis","Willem","Wouter","Derick", "Derrick","Kayla","Kirsten", "Aletta","Annatjie","Anneke","Annemarie","Beatrix","Betsie","Catharina", "Cornelia","Elsie","Engela","Ester","Gertruida","Hanlie","Hester", "Jacoba","Johanna","Katrina","Lenie","Magdalena","Marieke","Marieta", "Marlene","Marthina","Petronella","Renette","Ronel","Susanna","Suzanne", "Adriette","Anchen","Anzelle","Bianca","Carla","Chanelle","Chante", "Charize","Christelle","Corné","Daniël","Elaine","Elzette","Erika", "Estelle","Helene","Izelle","Jannie","Jeanette","Kobie", "Leanie","Liezl","Lindie","Lourens","Malan","Marnus","Morne", "Nadia","Natasha","Nicolette","Pieter-Jan","Ruan","Rudie","Stefan", "Mignonne","Mignon","Julian","Stephan","Marcel","Marcelle","Hannah", "Katerien","Jenna","Lodewikus","Esaiah","Lukas","Luke","Emil","Emile", "Astrid","Enid","Marko","Marco","Liesbet","Liesbeth","Ian","Iain", "Hugo","Kian","Kean","Ben","Hannes","Benjamin", "Barendina","Diederik","Gerhardus","Hermanus","Jacobus","Lodewyk", "Magdaleen","Matthys","Marthinus","Petronella","Philippus","Schalk", "Theodorus","Tjaart","Wessel","Wilhelmina","Wynand","Zacharias", "Adriaantjie","Gertjie","Hannetjie","Koosie","Pietie", "Sannie","Sussie","Willempie","Boetie","Bettie","Lettie","Martie", "Poppie","Tokkie", "Aada", "Aadhya", "Aarav", "Aariz", "Aaron", "Aarya", "Aasha", "Abbas", "Abd", "Abdallah", "Abdel-Rahman", "Abdelkader", "Abdoulaye", "Abdul", "Abdulaziz", "Abdulla", "Abdullah", "Abdullo", "Abdulrahman", "Abubakr", "AbulFazl", "Adam", "Adama", "Adele", "Adin", "Aditi", "Adomas", "Adrian", "Adriana", "Adrians", "Adéla", "Afonso", "Agnes", "Agustina", "Agustín", "Ahmad", "Ahmed", "Ahmet", "Aiden", "Aikaterini", "Aimar", "Aino", "Aisha", "Aisultan", "Aisyah", "Aitana", "Aiur", "Ajda", "Ajla", "Aksel", "Alanoud", "Albert", "Alberte", "Aldiyar", "Alejandro", "Aleks", "Aleksandar", "Aleksander", "Aleksandr", "Aleksandra", "Aleksandre", "Alessandro", "Alessia", "Alexander", "Alexandra", "Alexandru", "Alexey", "Alfie", "Ali", "Ali Asaf", "Ali-Reza", "Alice", "Alicja", "Alikhan", "Alina", "Aline", "Alinur", "Alisa", "Alise", "Aliya", "Alma", "Alparslan", "Alteo", "Althea", "Alysha", "Amahle", "Amaia", "Amal", "Amar", "Amara", "Amaris", "Amayra", "Ambra", "Ambre", "Amelia", "Amelija", "Amelja", "Amina", "Aminata", "Amine", "Amir", "Amir-Abbas", "Amir-Ali", "Amir-Hossein", "Amira", "Ammar", "Amy", "Amálie", "Amēlija", "An", "Ana", "Ana Maria", "Anahit", "Anar", "Anastasia", "Anastasija", "Anastasiya", "Andrea", "Andreas", "Andreea", "Andrei", "Andrej", "Andria", "Andrias", "Andriy", "Androula", "Ane", "Angel", "Angela", "Angeliki", "Angelina", "Angeline", "Angelo", "Anna", "Annie", "Anohito", "Antonella", "Antoni", "Antonio", "Antônia", "Antônio", "Anzu", "Ao", "Aoi", "Aoife", "Aputsiaq", "Aras", "Archie", "Areg", "Areni", "Ari", "Aria", "Ariana", "Arianna", "Ariel", "Arjun", "Arman", "Armen", "Armine", "Aron", "Arpi", "Artem", "Arthur", "Artiom", "Artur", "Artyom", "Aruuke", "Aruuzat", "Asel", "Asemahle", "Ashot", "Ashraqat", "Asilim", "Asiya", "Asja", "Asmita", "Assia", "Asta", "Astrid", "Asya", "Athanasios", "Atlas", "August", "Aurora", "Ava", "Aviana", "Avigail", "Awa", "Aya", "Ayala", "Ayalah", "Ayesha", "Aygun", "Ayim", "Ayla", "Aylin", "Ayoub", "Ayra", "Aysel", "Ayzere", "Ayşa", "Ayşe", "Azaria", "Azariah", "Aziz", "Azora Kiara", "Azra", "Aïcha", "Aþena", "Bader", "Bakary", "Bandar", "Banele", "Baran", "Barbara", "Barbare", "Batkhaаn", "Bautista", "Bayarmaa", "Baаtar", "Beatrice", "Beatriz", "Ben", "Benas", "Bence", "Benedita", "Benicio", "Benjamin", "Benjamín", "Berrdo", "Beshoi", "Bibek", "Biel", "Bilal", "Biljana", "Binita", "Bintou", "Bisera", "Bishal", "Bismah", "Bogdan", "Bogdana", "Boglárka", "Bolormaa", "Boris", "Brahim", "Bruno", "Camila", "Camille", "Carl", "Carla", "Carlos", "Carmen", "Carolina", "Catalina", "Cecília", "Celeste", "Celine", "Charbel", "Charles", "Charlie", "Charlotte", "Chedeline", "Chia-hao", "Chien-hung", "Chih-chiang", "Chih-hao", "Chih-ming", "Chih-wei", "Chin-lung", "Chloe", "Chloé", "Christian", "Christina", "Christos", "Chuluun", "Chun-chieh", "Chun-hung", "Cillian", "Ciro", "Clara", "Concepción", "César", "Daisy", "Dalal", "Dalila", "Damian", "Damjan", "Dan", "Danel", "Daniel", "Daniel Alejandro", "Daniela", "Daniels", "Daniil", "Danijel", "Danna", "Danylo", "Daria", "Darija", "Daris", "Davi", "David", "Davit", "Davud", "Defne", "Dejan", "Delfina", "Demetre", "Dhia", "Dhruv", "Diego", "Diego Alejandro", "Dimitar", "Dimitra", "Dimitrios", "Dion", "Djamel", "Djeneba", "Dmitry", "Dmytro", "Do-yun", "Doha", "Dominik", "Dominykas", "Dora", "Dorothy", "Dragan", "Dragana", "Duarte", "Dunja", "Dušan", "Dylan", "Dyllan", "Dániel", "Dārta", "Džan", "Ecrin", "Edoardo", "Edward", "Eeli", "Eevi", "Eino", "Eisha", "Eitan", "Eithan", "Elchin", "Elena", "Elene", "Eleni", "Elias", "Elie", "Elif", "Elija", "Elijah", "Elizabeth", "Elizaveta", "Eliška", "Ella", "Ellen", "Elli", "Ellie", "Elmar", "Elnur", "Elshan", "Elyas", "Elza", "Ema", "Eman", "Embla", "Emelia", "Emely", "Emil", "Emilia", "Emiliano", "Emilija", "Emiliya", "Emily", "Emilía", "Emine", "Emir", "Emma", "Emmanuel", "Emīls", "Esma", "Esperanza", "Esther", "Ethan", "Eun-woo", "Eva", "Evelina", "Evelyn", "Evens", "Evgeny", "Evie", "Eylül", "Eymen", "Ezekiel", "Fadi", "Fahad", "Fahd", "Faisal", "Fajr", "Fanta", "Farah", "Farida", "Farrah", "Farzana", "Fatemeh", "Fatemeh-Zahra", "Fatima", "Fatin", "Fatma", "Fatoumata", "Felipe", "Felix", "Fernanda", "Ferndo", "Fiadh", "Filip", "Finlay", "Finn", "Florence", "Fozia", "Fran", "Francesco", "Francisca", "Francisco", "Franciszek", "Frederick", "Freja", "Freya", "Frida", "Frieda", "Fátima", "Fūma", "Gabija", "Gabor", "Gabriel", "Gabriela", "Gabriele", "Gael", "Gagik", "Gamalat", "Gamila", "Gaspar", "Gayane", "George", "Georgi", "Georgia", "Georgios", "Gerónimo", "Gevorg", "Gianna", "Gilli", "Ginevra", "Giorgi", "Gita", "Giulia", "Gogo", "Googoosh", "Goran", "Gordana", "Grace", "Guadalupe", "Gunay", "Gunel", "Gustavs", "Guðrún", "Göktug", "Ha-eun", "Ha-joon", "Ha-rin", "Ha-yoon", "Habib", "Habiba", "Hadicha", "Halim", "Hamza", "Hana", "Hanna", "Hannah", "Harper", "Harraz", "Harris", "Harry", "Haru", "Haruma", "Harun", "Haruna", "Haruto", "Hasan", "Hashem", "Hasmik", "Hasnaa", "Hassan", "Hatice", "Hawa", "Hayk", "Heikapu", "Heitor", "Helena", "Helma", "Helmi", "Henry", "Herkus", "Hessa", "Himari", "Hina", "Hinano", "Hinata", "Hinato", "Hiro", "Hjørdis", "Hoda", "Hosna", "Hosniya", "Hossein", "Hovhannes", "Hudson", "Hugo", "Hur", "Huseyn", "Hussa", "Hussain", "Hussein", "Hydar", "Hàorán", "Hàoyǔ", "Hüseyin", "I-chun", "Ian", "Ibai", "Iben", "Ibrahim", "Ida", "Igor", "Iker", "Ilgar", "Ilija", "Iman", "Imene", "Iminathi", "Imogen", "Inaya", "Indira", "Inuk", "Inunnguag", "Inutsiaq", "Inès", "Ioane", "Ioanna", "Ioannis", "Ion", "Irati", "Irene", "Irina", "Isaac", "Isabel", "Isabella", "Isabelle", "Isak", "Isidora", "Isla", "Islande", "Itsuki", "Ivaana", "Ivalu", "Ivan", "Ivana", "Ivik", "Ivy", "Izaro", "Izz", "Jack", "Jacob", "Jad", "Jade", "Jakob", "Jakov", "Jakub", "James", "Jameson", "Jan", "Jana", "Javier", "Jelena", "Jennifer", "Jerónimo", "Jessica", "Ji-a", "Ji-an", "Ji-ho", "Ji-woo", "Ji-yoo", "Jiya", "Joe", "Joel", "John", "Jokūbas", "Jon", "Jonas", "Jordi", "Jorge", "Jori", "Josefa", "Joseph", "Joshua", "Josiah", "Josip", "José", "José Luis", "Jouri", "Jovan", "Jovana", "João", "Ju-won", "Juan", "Juan Andrés", "Juan Carlos", "Juana", "Jude", "Judeline", "Julen", "Jules", "Julia", "Juliana", "Julie", "Julieta", "Juliette", "Julija", "June", "Junior", "Jákup", "Jógvan", "Jón", "Jónas", "Jökull", "Júlia", "Jēkabs", "Kabir", "Kabita", "Kadiatou", "Kai", "Kaia", "Kairo", "Kajus", "Kaloyan", "Kamal", "Kamilė", "Karam", "Karen", "Karim", "Karima", "Karine", "Karolína", "Katerina", "Kathem", "Katla", "Kazi", "Keanu", "Keven", "Kevin", "Khadije", "Khaled", "Khawla", "Khongordzol", "Kiaan", "Kiara", "Kiran", "Kirollos", "Kiwa", "Klea", "Koa", "Konstantina", "Konstantinos", "Konul", "Kora", "Krishna", "Ksenija", "Kyra", "Kyriaki", "Kári", "Kārlis", "Laia", "Lamija", "Lan", "Lana", "Lara", "Latifa", "Laura", "Lavi", "Layla", "Lazar", "Lea", "Leah", "Leandra", "Leano", "Leen", "Leevi", "Lejla", "Lena", "Leni", "Lenna", "Leo", "Leon", "Leonardo", "Leonor", "Leordo", "Lesedi", "Lethabo", "Lethokuhle", "Lev", "Levente", "Levi", "Lewis", "Leyla", "Li-hua", "Lia", "Liam", "Lian", "Lianne", "Lidia", "Liepa", "Lile", "Lili", "Lilien", "Lilit", "Lilja", "Lillie", "Lilly", "Lily", "Lin", "Lina", "Linda", "Lio", "Lisakhanya", "Livia", "Liz", "Ljiljana", "Logan", "Lorenzo", "Louis", "Louise", "Lourenço", "Lovelie", "Lovely", "Lovro", "Luana", "Lubanzi", "Luca", "Lucas", "Lucia", "Luciana", "Lucija", "Lucía", "Ludovica", "Luis", "Luiz", "Luka", "Lukas", "Luknė", "Lukáš", "Lulwa", "Luna", "Lur", "Lusine", "Lwandle", "Lydia", "Lyn", "Lyna", "Léa", "Léna", "Léo", "Lía", "Lív", "Lėja", "Ma'soumeh", "Mabel", "Maddi", "Maeva", "Maha", "Mahamadou", "Mahammad", "Mahdi", "Mahesh", "Mahmoud", "Maia", "Maitê", "Maja", "Maksim", "Maksym", "Malachi", "Malak", "Malek", "Malen", "Maligiaq", "Malik", "Malthe", "Malu", "Mamadou", "Manaia", "Maneh", "Manish", "Manua", "Manuel", "Manuela", "Marama", "Marc", "Marcell", "Marcia", "Marco Antonio", "Marcos", "Mareva", "Margaret", "Margarida", "Mari", "Maria", "Maria Alice", "Mariam", "Mariami", "Mariana", "Marie", "Marija", "Marina", "Mario", "Marios", "Mariya", "Mark", "Markas", "Markel", "Marko", "Marks", "Markus", "Marta", "Martha", "Marti", "Martim", "Martin", "Martina", "Martí", "Martín", "Marwa", "Mary", "Marya", "Maryam", "Maryja", "María", "María Fernanda", "María José", "María Teresa", "María del Carmen", "Matas", "Matei", "Matej", "Mateo", "Matija", "Matilda", "Matilde", "Matteo", "Matthew", "Matthildur", "Matthías", "Mattia", "Mattias", "Matvey", "Matyáš", "Matías", "Matěj", "Maui", "Max", "Maxim", "Maximilian", "Maximiliano", "Maya", "Maysoun", "Maël", "Maša", "Mees", "Mehar", "Mehdi", "Mehmet", "Mei", "Mei-hui", "Mei-ling", "Melina", "Melisa", "Melissa", "Melokuhle", "Meriem", "Merjem", "Mersana", "Meryem", "Mia", "Michael", "Michail", "Michal", "Michalis", "Miguel", "Miguel Ángel", "Mihail", "Mikael", "Mikaere", "Mikayel", "Mikhail", "Miki", "Mikołaj", "Mila", "Milagrosa", "Milan", "Milana", "Milena", "Milica", "Millie", "Miloš", "Min-jun", "Mina", "Minato", "Minik", "Mio", "Mira", "Miraç", "Mirjana", "Mirlande", "Moana", "Modibo", "Moea", "Moeata", "Mohamed", "Mohammad", "Mohammad-Reza", "Mohammad-Taha", "Mohammed", "Mona", "Monte", "Moussa", "Muhamad", "Muhammad", "Muhammed", "Murad", "Mustafa", "Mykhaylo", "Myrlande", "Máté", "Mädïna", "Mía", "Míngzé", "Mùchén", "Mùyáng", "Nada", "Nagi", "Nagisa", "Nahia", "Naranbaatar", "Nare", "Narek", "Narine", "Natalia", "Natalija", "Nathalie", "Nathan", "Nathaniel", "Natália", "Natálie", "Naura", "Naya", "Nazanin-Zahra", "Naïm", "Nehir", "Nela", "Nelio", "Nesreen", "Neža", "Nia", "Nicole", "Nicolás", "Niel", "Niharika", "Nik", "Nika", "Nikau", "Niko", "Nikodem", "Nikol", "Nikola", "Nikolaos", "Nikoloz", "Nil", "Nilay", "Nils", "Nina", "Nino", "Nivi", "Niviaq", "Noa", "Noah", "Noam", "Noel", "Noemí", "Nomaan", "Noor", "Nora", "Norsaq", "Nouf", "Noûr", "Nuka", "Nur", "Nuray", "Nurislam", "Nurul", "Nutsa", "Nóa", "Odval", "Ofentse", "Oihan", "Oisha", "Oisin", "Oisín", "Oleksandr", "Oleksandra", "Olga", "Oliver", "Olivia", "Olivér", "Oliwia", "Omar", "Omer", "Omphile", "Ona", "Onni", "Oscar", "Oskar", "Osman", "Oumar", "Oumou", "Oyunbileg", "Pablo", "Panagiota", "Panagiotis", "Paneeraq", "Paninnguaq", "Paraskevi", "Pari", "Patricia", "Patricija", "Patrícia", "Pau", "Paul", "Paula", "Paulo", "Pedro", "Penelope", "Petar", "Peter", "Peterson", "Pierre", "Pipaluk", "Poema", "Pol", "Pola", "Polina", "Prakash", "Prasert", "Prem", "Princess", "Puteri", "Qillaq", "Rabina", "Rachid", "Radmila", "Rafael", "Ralfs", "Ramazan", "Ramona", "Ramón", "Rania", "Raphael", "Raphaël", "Raquel", "Rashad", "Rasmus", "Raul", "Ravi", "Raya", "Rayana", "Reem", "Reema", "Refael", "Regina", "Rei", "Reina", "Relja", "Ren", "Renata", "Rethabile", "Reza", "Ria", "Ricardo", "Riccardo", "Richard", "Riko", "Rin", "Rita", "Roan", "Robert", "Roberts", "Robin", "Roel", "Roghayyeh", "Roko", "Roman", "Ronja", "Rory", "Rose", "Rose-Merline", "Rosie", "Rosmery", "Rowan", "Roxana", "Ruòxī", "Rían", "Saar", "Safija", "Safiya", "Saga", "Sahar", "Said", "Sakeena", "Sakineh", "Sakura", "Saliha", "Salik", "Salma", "Salomé", "Sama", "Samantha", "Samir", "Samuel", "Samvel", "Samyar", "Sandra", "Santiago", "Saqib", "Sara", "Sarah", "Sebastian", "Sebastián", "Sekou", "Selim", "Selma", "Sem", "Seo-ah", "Seo-jun", "Seo-yun", "Sergei", "Sesili", "Sevda", "Sevinj", "Shahd", "Shahem", "Shahid", "Shaikha", "Shaimaa", "Shams", "Shayma", "Sheikh", "Sherifa", "Shivansh", "Shristi", "Shu-chen", "Shu-chuan", "Shu-fen", "Shu-hua", "Shu-hui", "Si-woo", "Siddhartha", "Sienna", "Simona", "Siphosethu", "Sita", "Siti", "Snezana", "Snežana", "Sobia", "Sofi", "Sofia", "Sofie", "Sofija", "Sofiya", "Sofía", "Solomiya", "Somayyeh", "Somboon", "Somchai", "Somporn", "Somsak", "Sonia", "Soo-ah", "Sophia", "Sophie", "Souleymane", "Stanisław", "Stanley", "Stefan", "Stella", "Stevenson", "Suha", "Sukhbaаtar", "Sultan", "Sumayah", "Sunita", "Susan", "Susanna", "Suzana", "Syed", "Szymon", "Sára", "Sóley", "Sólja", "Sō", "Sōma", "Tadhg", "Taha", "Taim", "Tamar", "Tamatoa", "Tapuarii", "Tara", "Tarana", "Tareq", "Tarita", "Tatiana", "Tatsuki", "Tehei", "Teiki", "Teiva", "Teo", "Teodor", "Teodora", "Tereza", "Tess", "Teura", "Teva", "Theo", "Theodor", "Theodore", "Thiago", "Thomas", "Théo", "Tiago", "Tiare", "Tigran", "Tim", "Timofey", "Titaina", "Titaua", "Tobias", "Toivo", "Tom", "Tommaso", "Tomyris", "Tomás", "Tomáš", "Trinidad", "Tróndur", "Tuleen", "Tunar", "Turki", "Uiloq", "Ulloriaq", "Umar", "Uri", "Usman", "Uta", "Vaea", "Valdemar", "Valentin", "Valentina", "Valeria", "Valter", "Vamika", "Varvara", "Vasileios", "Vasilije", "Vasiliki", "Vasilisa", "Vedant", "Venla", "Vera", "Veronika", "Vesna", "Vicente", "Victor", "Victor Hugo", "Victoria", "Viktor", "Viktoria", "Viktorie", "Viktoriya", "Viktoría", "Viktória", "Violeta", "Viraj", "Vita", "Vittoria", "Vladyslav", "Vojtěch", "Vugar", "Vuk", "Vusal", "Vusala", "Vár", "Väinö", "Wan", "Wassim", "Wateen", "Wen-Hsiung", "Widelene", "William", "Willow", "Wilson", "Ximena", "Xīnyí", "Ya-ting", "Yamato", "Yara", "Yasmin", "Yasmine", "Yasna", "Yassin", "Ye-jun", "Yehuda", "Yekaterina", "Yelena", "Yeva", "Yoana", "Younès", "Yousef", "Yousouf", "Youssef", "Yu-jun", "Yua", "Yuina", "Yulia", "Yuna", "Yusef", "Yusif", "Yusuf", "Yìchén", "Yìhán", "Yìzé", "Yīnuò", "Yūma", "Yūna", "Yǐmò", "Yǔtóng", "Yǔxuān", "Yǔxī", "Yǔzé", "Zahid", "Zahir", "Zahra", "Zainab", "Zala", "Zalán", "Zehra", "Zeinab", "Zeynab", "Zeynep", "Zina", "Zion", "Zoe", "Zofia", "Zoran", "Zoé", "Zuzanna", "Zümra", "Zǐhán", "than", "thaniel", "Àlex", "Ádám", "Álvaro", "Ámbar", "Ángel", "Éabha", "Édouard", "Óliver", "Ömer", "Ömer Asaf", "İnci", "İsmail", "Şerife", "Žan", ]

        # Create name replacement pattern (case-insensitive word boundaries)
        names_pattern = r"\b(?:" + "|".join(re.escape(name) for name in self.common_names) + r")\b"
        self.names_regex = re.compile(names_pattern, re.IGNORECASE)

        # Numeric normalization patterns (replace numbers with <NUM> placeholder)
        # Currency-aware pattern: preserve currency prefix like "r " or "R "
        self.currency_num = re.compile(r"(?<=[rR])\s*\d+[.,]?\d*", re.IGNORECASE)

        # General decimal numbers (with thousands separators)
        self.decimal_num = re.compile(
            r"""
            \b
            \d{1,3}
            (?:[ \u00A0]?\d{3})*      # optional thousands groups
            (?:[.,]\d+)?              # optional decimal part
            \b
            (?!\s*\.)                 # don't eat into IPs
            (?!\d)                    # don't match if followed by more digits
            """,
            re.VERBOSE,
        )

        # Years pattern (1800-2099) - keep these literal
        self.years = re.compile(r"\b(?:1[89]\d{2}|20\d{2}|21\d{2})\b")

    def is_emoji_char(self, cp: int) -> bool:
        """Check if character is an emoji"""
        return (
            0x1F300 <= cp <= 0x1FAFF or  # main emoji blocks
            0x1F1E6 <= cp <= 0x1F1FF or  # regional indicators (flags)
            0x2600  <= cp <= 0x26FF  or  # Misc symbols
            0x2700  <= cp <= 0x27BF       # Dingbats
        )

    def is_allowed_char_clean7(self, ch: str) -> bool:
        """Character filter from data_cleaning7.py"""
        cp = ord(ch)
        cat = unicodedata.category(ch)

        if ch in (" ", "\t"):
            return True
        if ch.isdigit():
            return True
        if cat == "Sc":  # Currency symbols
            return True
        if ch in self.allowed_punct_clean7:
            return True
        if cat.startswith("L"):
            name = unicodedata.name(ch, "")
            if "LATIN" in name:
                return True
        return False

    def is_allowed_char_clean8(self, ch: str) -> bool:
        """Stricter character filter from data_cleaning8.py"""
        if ch in (" ", "\t"):
            return True
        if ch.isdigit():
            return True

        cat = unicodedata.category(ch)
        if cat == "Sc":  # Currency symbols
            return True
        if ch in self.allowed_punct_clean8:
            return True
        if ch in self.allowed_letters:
            return True
        return False

    def clean_line(self, text: str) -> str:
        """Apply all cleaning steps to a single line"""
        line = text.rstrip("\n")

        # === STEP 1: Initial cleanup (from data_cleaning.py) ===
        stripped = line.strip()
        if len(stripped) <= 1:
            return ""
        line = stripped

        # === EARLY REPLACEMENT: Replace URLs/emails/names BEFORE punctuation normalization ===
        # This prevents punctuation spacing rules from breaking them
        line = self.url_simple.sub("<URL>", line)
        line = self.email_normal.sub("<EMAIL>", line)
        line = self.names_regex.sub("<NAME>", line)  # Replace common names with <NAME>
        # Note: No need for "broken" patterns since we catch them before they break

        # === AFRIKAANS ABBREVIATIONS: Fix common ones BEFORE punctuation spacing ===
        # This prevents punctuation rules from breaking abbreviations later
        for pattern, replacement in self.afrikaans_abbrev_patterns:
            line = pattern.sub(replacement, line)

        # === AFRIKAANS-SPECIFIC: Apply ñ replacements correctly ===
        line = unicodedata.normalize("NFC", line)
        # 1. ŉ (U+0149) is specifically the Afrikaans character → 'n
        line = line.replace("\u0149", "'n")  # ŉ → 'n
        # 2. Standalone ñ/ń → 'n (Afrikaans definite article)
        line = self.standalone_n_chars.sub("'n", line)  # standalone ñ/ń → 'n
        # 3. ñ/ń inside words → n (normalize borrowed words: españa → espan)
        line = re.sub(r"[\u00F1\u0144\u00D1\u0143]", "n", line)  # remaining ñ/ń/Ñ/Ń → n

        # DON'T remove quotes yet - do this later after all replacements
        # line = self.remove_all_double_quotes.sub("", line)
        # line = self.remove_lonely_apostrophes.sub("", line)

        # Remove leading junk
        line = self.leading_junk.sub("", line)

        # Fix spacing around punctuation
        line = self.space_before_punct.sub(r"\1", line)

        # Brace spacing
        line = self.space_after_open_brace.sub(r"\1", line)
        line = self.space_before_close_brace.sub(r"\1", line)
        line = self.no_space_before_open.sub(r"\1 \2", line)
        line = self.no_space_after_close.sub(r"\1 \2", line)

        # Fix ellipses
        line = self.ellipsis_plus_period.sub("...", line)

        # Remove double punctuation
        line = self.multi_same_punct.sub(lambda m: m.group(1), line)

        def _dots_repl(m: re.Match) -> str:
            return "..." if len(m.group(0)) == 3 else "."
        line = self.multi_dots.sub(_dots_repl, line)

        line = self.double_commas.sub(",", line)
        line = self.double_periods.sub(".", line)
        line = self.end_punct_runs.sub(lambda m: m.group(2)[-1], line)

        # Remove double spaces
        line = self.double_spaces.sub(" ", line)
        line = self.trailing_spaces.sub("", line)

        # === STEP 2: Lowercasing (from data_cleaning2.py) ===
        line = line.lower()

        # Restore placeholder capitalization (they get lowercased above)
        line = re.sub(r"<name>", "<NAME>", line, flags=re.IGNORECASE)
        line = re.sub(r"<url>", "<URL>", line, flags=re.IGNORECASE)
        line = re.sub(r"<email>", "<EMAIL>", line, flags=re.IGNORECASE)
        line = re.sub(r"<phone>", "<PHONE>", line, flags=re.IGNORECASE)
        line = re.sub(r"<num>", "<NUM>", line, flags=re.IGNORECASE)
        line = re.sub(r"<emoji>", "<EMOJI>", line, flags=re.IGNORECASE)

        # === STEP 3: More punctuation fixes (from data_cleaning3.py) ===
        line = self.dots_2plus.sub("...", line)
        line = self.ellipsis_plus_period_clean3.sub("...", line)
        line = self.spaces_before_punct_clean3.sub(r"\1", line)

        # === STEP 4: Spacing after punctuation (from data_cleaning4.py) ===
        line = self.ellipsis_triple_need_space.sub("... ", line)
        line = self.ellipsis_char_need_space.sub("… ", line)
        line = self.ellipsis_triple_multi_space.sub("... ", line)
        line = self.ellipsis_char_multi_space.sub("… ", line)
        line = self.punct_need_space.sub(r"\1 ", line)
        line = self.punct_multi_space.sub(r"\1 ", line)
        line = self.leading_punct_or_space.sub("", line)

        # === STEP 5: Bullet removal (from data_cleaning5.py) ===
        line = self.leading_punct_or_space_bullets.sub("", line)

        # === STEP 6: Remove bullets anywhere and dedupe (from data_cleaning6.py) ===
        line = self.bullets_anywhere.sub(" ", line)
        line = self.multi_space_clean6.sub(" ", line)

        # === STEP 7: Unicode normalization and character filtering (from data_cleaning7.py) ===
        line = unicodedata.normalize("NFC", line)

        # Apply character replacements BEFORE filtering (ñ already done earlier)
        line = self.repl_regex_clean7.sub(lambda m: self.replacements_clean7[m.group(0)], line)

        # Other character replacements
        line = self.ellipsis_to_dots.sub("...", line)   # … → ...

        # Normalize dashes: en-dash (–) and em-dash (—) → hyphen (-)
        line = re.sub(r"[–—]", "-", line)

        # Replace emojis with placeholder BEFORE character filtering
        line = re.sub(r"[\U0001F300-\U0001FAFF\u2600-\u26FF\u2700-\u27BF]+", "<EMOJI>", line)

        # Filter characters AFTER replacements (emojis already handled)
        out_chars = []
        for ch in line:
            cp = ord(ch)
            cat = unicodedata.category(ch)

            # Emojis already replaced with <EMOJI>
            # Drop control/format chars
            if cat in self.control_or_format_cats:
                continue
            # Keep allowed chars
            if self.is_allowed_char_clean7(ch):
                out_chars.append(ch)

        line = re.sub(r" {2,}", " ", "".join(out_chars)).strip()

        # === STEP 8: Stricter character filtering (from data_cleaning8.py) ===
        line = unicodedata.normalize("NFC", line)

        # Apply stricter filtering (ñ should already be replaced by now)
        out = []
        for ch in line:
            cat = unicodedata.category(ch)
            # Drop control/format chars
            if cat in self.control_or_format_cats:
                continue
            # Keep only strictly allowed chars
            if self.is_allowed_char_clean8(ch):
                out.append(ch)

        line = re.sub(r" {2,}", " ", "".join(out)).strip()

        # === STEP 9: URLs, superscripts, etc. (from data_cleaning9.py) ===
        line = self.ellipsis_char_clean9.sub("...", line)

        # URLs/emails already replaced early - just handle remaining cleanup
        line = self.supersub.sub("", line)
        # Apply n-variant replacements again (this handles any remaining ñ/ń cases)
        line = self.n_variants.sub("'n", line)
        line = self.standalone_n.sub("'n", line)
        line = re.sub(r" {2,}", " ", line).strip()

        # === STEP 10: Remove numbered list markers (from data_cleaning10.py) ===
        line = self.leading_num_item.sub("", line, count=1)
        line = line.lstrip()
        line = re.sub(r" {2,}", " ", line)

        # === STEP 11: Phones, etc. (from data_cleaning11.py) ===
        # Emails already handled early - just handle phones
        line = self.phone_plus27.sub("<PHONE>", line)
        line = self.phone_zero.sub("<PHONE>", line)

        # These still get removed (not meaningful structure)
        line = self.parens_number.sub("", line)
        line = self.leading_num_colon.sub("", line, count=1)
        line = self.leading_n_space.sub(r"'n\1", line, count=1)
        line = re.sub(r" {2,}", " ", line).strip()

        # === STEP 12: Long ellipses (from data_cleaning12.py) ===
        line = self.dots_4plus.sub("...", line)

        # === STEP 13: Abbreviations and numeric normalization (from data_cleaning13.py) ===
        line = self.abbrev_dots.sub(".", line)

        # Numeric normalization: replace numbers with <NUM> placeholder
        # BUT preserve years (1800-2099) by temporarily marking them
        line = self.years.sub(lambda m: f"__YEAR_{m.group(0)}__", line)

        # Replace currency amounts: "r 12,50" -> "r <NUM>"
        line = self.currency_num.sub(" <NUM>", line)

        # Replace other decimal numbers with <NUM>
        line = self.decimal_num.sub("<NUM>", line)

        # Restore preserved years
        line = re.sub(r"__YEAR_(\d{4})__", r"\1", line)

        # Normalize South African currency: "r <NUM>" -> "R<NUM>"
        line = re.sub(r" r <NUM>", " R<NUM>", line)

        # Collapse consecutive <NUM> tokens: "<NUM><NUM>" or "<NUM> <NUM>" -> "<NUM>"
        line = re.sub(r"<NUM>(?:\s*<NUM>)+", "<NUM>", line)

        line = re.sub(r" {2,}", " ", line).strip()

        # === FINAL STEP: Keep quotes normalized (don't remove) ===
        # Skip quote removal entirely - keep normalized quotes for linguistic structure
        # This preserves quoted speech, titles, etc. which have semantic meaning
        # Also preserves Afrikaans contractions: ek's, jy's, hy's, sy's, ons's, julle's,
        # hulle's, hier's, daar's, jy't, hy't, sy't, 'k, 't, 'n, s'n, 's

        line = re.sub(r" {2,}", " ", line).strip()

        # === CRITICAL FIX: Restore Afrikaans "'n" (the definite article) ===
        # Pattern: standalone "n" that should be "'n"
        # Use word boundaries to detect standalone n
        line = re.sub(r'\bn\b', "'n", line)  # Any standalone "n" -> "'n"

        # Final cleanup
        line = re.sub(r" {2,}", " ", line).strip()

        # === VERY FINAL FIX: Clean up multiple consecutive apostrophes ===
        # This must be at the very end after all other processing
        line = re.sub(r"'{2,}", "'", line)  # Replace 2 or more apostrophes with just one

        # === FINAL CLEANUP: Remove floating/isolated apostrophes ===
        # Remove apostrophes that are standalone or only preceded by punctuation
        # Examples: "(' " -> "(", "[ ' ]" -> "[ ]", " ' " -> " "
        line = re.sub(r"(?<=[\(\[\{\s])\s*'\s*(?=[\)\]\}\s,\.;:!?])", "", line)  # apostrophe between punct/space
        line = re.sub(r"^\s*'\s*", "", line)   # apostrophe at start of line
        line = re.sub(r"\s*'\s*$", "", line)   # apostrophe at end of line
        line = re.sub(r"\s+'\s+", " ", line)   # apostrophe surrounded by spaces

        # === FIX: Restore 'n at beginning of line if needed ===
        # If line starts with "n " (standalone n), make it "'n "
        line = re.sub(r"^n\s", "'n ", line)

        # === FIX: Remove spaces around brackets ===
        # Remove space after opening brackets: "( 'n" -> "('n"
        line = re.sub(r"([\(\[\{])\s+", r"\1", line)
        # Remove space before closing brackets: "'n )" -> "'n)"
        line = re.sub(r"\s+([\)\]\}])", r"\1", line)

        # Final space cleanup
        line = re.sub(r" {2,}", " ", line).strip()

        # Final cleanup - if line becomes empty or just whitespace, return empty
        if not line or line.isspace():
            return ""

        return line

    def process_file(self, input_path: str, output_path: str) -> tuple[int, int]:
        """Process entire file, returning (lines_processed, lines_kept)"""
        lines_processed = 0
        lines_kept = 0

        with open(input_path, "r", encoding="utf-8") as fin, \
             open(output_path, "w", encoding="utf-8") as fout:

            for line in fin:
                lines_processed += 1
                cleaned = self.clean_line(line)

                if cleaned and cleaned not in self.seen_lines:
                    self.seen_lines.add(cleaned)
                    fout.write(cleaned + "\n")
                    lines_kept += 1

        return lines_processed, lines_kept


def main():
    parser = argparse.ArgumentParser(
        description="Comprehensive Afrikaans text cleaner combining all cleaning steps",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("input_file", help="Input text file to clean")
    parser.add_argument("output_file", help="Output file for cleaned text")
    parser.add_argument("-v", "--verbose", action="store_true",
                       help="Print verbose output")

    args = parser.parse_args()

    try:
        cleaner = AfrikaansTextCleaner()
        processed, kept = cleaner.process_file(args.input_file, args.output_file)

        if args.verbose:
            print(f"Processed: {processed} lines")
            print(f"Kept: {kept} lines ({kept/processed*100:.1f}% retention)")
            print(f"Duplicates removed: {processed - kept}")

        print(f"✅ Cleaning complete: {args.input_file} → {args.output_file}")
        print(f"   {kept} unique lines kept from {processed} processed")

    except FileNotFoundError:
        print(f"Error: Input file '{args.input_file}' not found", file=sys.stderr)
        sys.exit(1)
    except PermissionError:
        print(f"Error: Permission denied accessing files", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()