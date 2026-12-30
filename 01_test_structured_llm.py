import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

# =============================================================================
# ΡΥΘΜΙΣΕΙΣ
# =============================================================================
MODEL_NAME = "gemini-2.5-flash"  # Εναλλακτικά: "gemini-3.5-flash-lite"

SAMPLE_TEXT = """
Η εταιρεία TechHellas ιδρύθηκε στην Αθήνα το 2020 από την Ελένη Παπαδοπούλου και τον Νίκο Γεωργίου.
Η TechHellas αναπτύσσει το σύστημα SmartGridAI, το οποίο χρησιμοποιεί το μοντέλο Gemini
για να προβλέπει την κατανάλωση ενέργειας. Το SmartGridAI εγκαταστάθηκε σε πιλοτικό στάδιο
σε συνεργασία με τον ΔΕΔΔΗΕ στη Θεσσαλονίκη και μείωσε τις απώλειες δικτύου κατά 12%.
""".strip()

SYSTEM_INSTRUCTION = """Είσαι ειδικός στην κατασκευή Knowledge Graphs (Γράφων Γνώσης) για GraphRAG.
Διάβασε το παρεχόμενο κείμενο και εξήγαγε:
1. Όλες τις σημαντικές οντότητες (entities) με καθαρό, κανονικοποιημένο όνομα, τύπο και σύντομη περιγραφή.
2. Όλες τις ξεκάθαρες σχέσεις (relationships) μεταξύ των οντοτήτων που εξήγαγες.

Κανόνες:
- Χρησιμοποίησε τα ίδια ακριβώς ονόματα οντοτήτων στα source/target των σχέσεων.
- Μην επινοείς πληροφορίες που δεν υπάρχουν στο κείμενο.
- Γράψε τις περιγραφές και τις σχέσεις στα Ελληνικά.
"""


# =============================================================================
# ΣΧΗΜΑ ΔΕΔΟΜΕΝΩΝ (PYDANTIC MODELS)
# =============================================================================
class Entity(BaseModel):
    name: str = Field(description="Όνομα της οντότητας (π.χ. TechHellas, Αθήνα, Ελένη Παπαδοπούλου)")
    type: str = Field(
        description="Κατηγορία οντότητας (π.χ. Οργανισμός, Πρόσωπο, Τοποθεσία, Τεχνολογία, Προϊόν, Μέτρηση)"
    )
    description: str = Field(description="Σύντομη περιγραφή της οντότητας με βάση το κείμενο")


class Relationship(BaseModel):
    source: str = Field(description="Όνομα της οντότητας-αφετηρίας")
    relation: str = Field(
        description="Σύντομη ετικέτα σχέσης σε ΚΕΦΑΛΑΙΑ με underscores (π.χ. ΙΔΡΥΣΕ, ΕΔΡΕΥΕΙ_ΣΕ, ΧΡΗΣΙΜΟΠΟΙΕΙ)"
    )
    target: str = Field(description="Όνομα της οντότητας-στόχου")
    description: str = Field(description="Σύντομη εξήγηση της σχέσης με βάση το κείμενο")
    weight: float = Field(
        default=1.0,
        ge=0.0,
        le=10.0,
        description="Ισχύς/σημαντικότητα της σχέσης από 1.0 (αδύναμη) έως 10.0 (πολύ ισχυρή)",
    )


class GraphExtraction(BaseModel):
    entities: list[Entity] = Field(description="Λίστα οντοτήτων που εντοπίστηκαν στο κείμενο")
    relationships: list[Relationship] = Field(description="Λίστα σχέσεων μεταξύ των οντοτήτων")


def extract_graph(client: genai.Client, text: str) -> GraphExtraction:
    """Καλεί το Gemini API ζητώντας αυστηρά δομημένη απάντηση JSON (Structured Output)."""
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=f"Εξήγαγε τις οντότητες και τις σχέσεις από το παρακάτω κείμενο:\n\n{text}",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=GraphExtraction,
            temperature=0.0,
        ),
    )

    if response.parsed is not None:
        return response.parsed
    return GraphExtraction.model_validate_json(response.text)


def main():
    # 1. Φορτώνουμε το API key από το .env
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_api_key_here":
        print("Σφάλμα: Βάλε πρώτα το πραγματικό σου GEMINI_API_KEY στο αρχείο .env!")
        return

    # 2. Αρχικοποιούμε τον Gemini client
    client = genai.Client(api_key=api_key)

    # 3. Ζητάμε δομημένη εξαγωγή οντοτήτων & σχέσεων
    print(f"Σύνδεση με το Gemini API ({MODEL_NAME})...")
    print("\n--- Κείμενο εισόδου ---")
    print(SAMPLE_TEXT)

    result = extract_graph(client, SAMPLE_TEXT)

    # 4. Εμφανίζουμε όμορφα τις οντότητες (κόμβοι / nodes)
    print(f"\n--- Οντότητες / Κόμβοι ({len(result.entities)}) ---")
    for i, entity in enumerate(result.entities, start=1):
        print(f"{i}. [{entity.type}] {entity.name} — {entity.description}")

    # 5. Εμφανίζουμε τις σχέσεις (ακμές / edges)
    print(f"\n--- Σχέσεις / Ακμές ({len(result.relationships)}) ---")
    for i, rel in enumerate(result.relationships, start=1):
        print(
            f"{i}. ({rel.source}) --[{rel.relation} | weight={rel.weight}]--> ({rel.target})"
            f"\n   ↳ {rel.description}"
        )

    # 6. Εμφανίζουμε και το ακατέργαστο JSON για να δεις τη μορφή αποθήκευσης
    print("\n--- Καθαρό JSON (Pydantic) ---")
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
