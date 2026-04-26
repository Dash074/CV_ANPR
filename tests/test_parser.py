from pathlib import Path

from anpr.data.parser import extract_plate_text_from_filename, parse_annotation_xml


def test_parse_annotation_xml_extracts_number_plate_text_attributes(tmp_path: Path) -> None:
    """Parsing a valid XML should yield correct plate text and bbox per object."""
    img_folder = tmp_path / "images"
    img_folder.mkdir()
    (img_folder / "car.jpg").write_bytes(b"test")

    annotation_file = tmp_path / "sample.xml"
    annotation_file.write_text(
        """<annotation>
  <filename>car.jpg</filename>
  <object>
    <name>number_plate</name>
    <bndbox>
      <xmin>10</xmin>
      <ymin>20</ymin>
      <xmax>100</xmax>
      <ymax>60</ymax>
    </bndbox>
    <attributes>
      <attribute>
        <name>number_plate_text</name>
        <value>MH 12 AB 1234</value>
      </attribute>
    </attributes>
  </object>
  <object>
    <name>number_plate</name>
    <bndbox>
      <xmin>120</xmin>
      <ymin>30</ymin>
      <xmax>240</xmax>
      <ymax>80</ymax>
    </bndbox>
    <attributes>
      <attribute>
        <name>number_plate_text</name>
        <value>NUMBER</value>
      </attribute>
    </attributes>
  </object>
</annotation>""",
        encoding="utf-8",
    )

    parsed = parse_annotation_xml(annotation_file, img_folder)
    assert len(parsed) == 2
    assert parsed[0].plate_text == "MH12AB1234"
    assert parsed[0].bbox == (10, 20, 100, 60)
    assert parsed[1].plate_text == ""
    assert parsed[1].object_index == 1


def test_extract_plate_text_from_filename_supports_space_separated_plate() -> None:
    """Space-separated plate strings in filenames should be normalised."""
    extracted = extract_plate_text_from_filename("KA 00 AA 5036")
    assert extracted == "KA00AA5036"
