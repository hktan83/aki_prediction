import xml.etree.ElementTree as ET
import base64
import gzip
import numpy as np
#--------------------------------------------------------
def set_bit(v, index, x):
    """
        Set the index:th bit of v to 1 if x is truthy,
        else to 0, and return the new value.
    """
    mask = 1 << index   # Compute mask, an integer with just bit 'index' set.
    v &= ~mask          # Clear the bit indicated by the mask (if x is False)
    if x:
        v |= mask         # If x was True, set the bit indicated by the mask.
    return v            # Return the result, we're done.

#--------------------------------------------------------


def decode_waveform_file(xml_filename):

    waveform_segments = []

    # Support compressed and uncompressed XML
    if str(xml_filename).endswith(".gz"):
        with gzip.open(xml_filename, "rb") as file:
            root = ET.parse(file).getroot()
    else:
        root = ET.parse(xml_filename).getroot()

    # Preserve recording timestamps
    for cpc in root.findall(".//cpc"):

        timestamp = cpc.get("datetime")
        timezone_offset = cpc.get("tzoffset")

        for mg in cpc.findall(".//mg"):

            channel = mg.get("name")

            metadata = {
                m.get("name"): (m.text or "").strip()
                for m in mg.findall("m")
            }

            wave_b64 = metadata.get("Wave")

            if not wave_b64:
                continue

            # Decode signed 16-bit little-endian samples
            wave_bytes = base64.b64decode(wave_b64)

            raw_values = np.frombuffer(
                wave_bytes,
                dtype="<i2"
            ).copy()

            gain_original = float(
                metadata["Gain"]
            ) if metadata.get("Gain") else np.nan

            offset = float(
                metadata["Offset"]
            ) if metadata.get("Offset") else np.nan

            # Preserve existing MOVER gain corrections
            gain_corrected = {
                "GE_ART": 0.25,
                "INVP1": 0.01
            }.get(channel, gain_original)

            hz = float(metadata.get("Hz") or 0)
            points = int(metadata.get("Points") or 0)

            waveform_segments.append({
                "channel": channel,
                "timestamp": timestamp,
                "timezone_offset": timezone_offset,
                "sample_rate_hz": hz,
                "expected_points": points,
                "decoded_points": len(raw_values),
                "gain_original": gain_original,
                "gain_corrected": gain_corrected,
                "offset": offset,
                "raw_values": raw_values
            })

    return waveform_segments



def process_waveform_file(xml_filename):
    # 1. Parse the XML file
    tree = ET.parse(xml_filename)
    root = tree.getroot()

    patient_data = {} # Empty dictionary to hold all the data

    # 2. Find all <mg> (Measurement Group) tags anywhere in the file
    # This automatically bypasses the <cpcArchive>/<cpc>/<device>/<measurements> hierarchy
    for mg in root.findall('.//mg'):
        mg_name = mg.get('name')
        print(f"\n--- Processing Measurement Group: {mg_name} ---")
        
        # Initialize variables for this specific measurement group
        wave_b64 = ''
        offset = 0
        gain = 1.0
        hz = 0
        points = 0
        
        # 3. Loop through all <m> tags inside this <mg> tag
        for m in mg.findall('m'):
            m_name = m.get('name')
            
            # Safely get the text (some tags might be empty)
            text_val = m.text.strip() if m.text else ''
            
            if m_name == 'Offset':
                offset = int(text_val)
                
            elif m_name == 'Gain':
                # Apply the specific dataset gain overrides
                if mg_name == 'GE_ART':
                    gain = 0.25
                elif mg_name == 'INVP1':
                    gain = 0.01
                else:
                    gain = float(text_val)
                    
            elif m_name == 'Wave': # Fixed the indentation here from the original script
                wave_b64 = text_val
                
            elif m_name == 'Hz':
                hz = int(text_val)
                
            elif m_name == 'Points':
                points = int(text_val)

        # 4. If we found wave data, decode it
        if wave_b64:
            # Convert the base64 string into a bytes array
            wave_bytes = base64.b64decode(wave_b64)
            binwave = []
            
            # Convert the bytes array into Int values (2 bytes per integer)
            for i in range(0, len(wave_bytes) - 1, 2):
                # Reconstruct the 16-bit integer (little-endian)
                t = wave_bytes[i] + (wave_bytes[i+1] * 256)
                
                # Two's complement conversion (handles negative numbers)
                t = set_bit(t, 15, 0) + (-32768) * (t >> 15)
                
                # Adjust by gain & offset, then add to final array
                final_value = (t * gain) + offset
                binwave.append(final_value)

            print(f"Sample Rate: {hz} Hz")
            print(f"Data Points Expected: {points} | Decoded: {len(binwave)}")
            print(f"First 10 values: {binwave[:10]}")
            
            patient_data[mg_name] = {
                'sample_rate_hz': hz,
                'waveform_points': binwave
            }
        else:
            print("No waveform data found in this group.")

    return patient_data






# Original file contents:
'''
#--------------------------------------------------------
import base64

def set_bit(v, index, x):
    """
        Set the index:th bit of v to 1 if x is truthy,
        else to 0, and return the new value.
    """
    mask = 1 << index   # Compute mask, an integer with just bit 'index' set.
    v &= ~mask          # Clear the bit indicated by the mask (if x is False)
    if x:
        v |= mask         # If x was True, set the bit indicated by the mask.
    return v            # Return the result, we're done.

#--------------------------------------------------------
# Pull the XML 'm' values in - this comes from the measurement portion
wave = ''
offset = 0
gain = 0
hz = 0
points = 0
binwave = []

for m in mg:
      if (m.attrib["name"] == 'Offset'):
            offset = int(m.text)
      elif (m.attrib["name"] == 'Gain'):
            # GAIN is not correct in the XML for pressures
            if (mg.get('name') == 'GE_ART'):
                  gain = 0.25
            elif (mg.get('name') == 'INVP1'):
                  gain = 0.01
            else:
                  gain = float(m.text)
            elif (m.attrib["name"] == 'Wave'):
                  wave = m.text
            elif (m.attrib["name"] == 'Hz'):
                  hz = int(m.text)
            elif (m.attrib["name"] == 'Points'):
                  points = int(m.text)

# Convert the base64 char string from the XML into
# SmallInt (0-255) array
wave = base64.b64decode(wave)

# Convert the SmallInt array into Int values
# pairs of the wave array --> single int value
for i in range (0,len(wave)-1,2):
      t = (wave[i]) + wave[i+1]*256
      # This is dense: left side CLEARS the 15th bit. Right side
      #    substracts -32768 from the number if that bit was '1'
      #    before it was cleared
      # (t >> 15) grabs the last bit (shifts), leaving 1 or 0
      t = set_bit(t,15,0) + (-32768)*(t >> 15)

      # Adjust by gain & offset then add to bin array
      t = t*gain + offset
      binwave.append(t)
'''