"""
Create a SQL file that contains IPL compounds with the following information
- names in different conventions (pieces, ArchLips, LipidMaps, if applicable)
- Mass
- formula
- properties: DBE, AI, kendrick mass, kendrick mass defect
- SMILES
- Inchy
- other sources (LipidMaps, ArchLipids, MSDIAL, pubchem)
- references
"""
from msIO.feature_managers.db import Library

# used for lockups
reference_lib = Library(r"C:\Users\Yannick Zander\Downloads\library_arch_mp1_msdial_jul.sqlite")

# all possible combinations of head and cores within reasonable chain lengths and modifications


if __name__ == '__main__':
    sql_file = r'C:\Users\Yannick Zander\Downloads\temp_maspim\atlas.db'
