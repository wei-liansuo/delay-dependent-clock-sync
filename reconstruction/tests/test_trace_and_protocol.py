import numpy as np
from array_rebuild.traces import load_directions
from array_rebuild.run import choose
from array_rebuild.statistics import holm


def test_timestamp_integer_precision_and_causal_pairing(tmp_path):
    p=tmp_path/'trace.csv'
    p.write_text('seq_id,capture_ts,msg_type,t1,t2,t3,t4\n'
                 '0,1,sync,1774345754770635872,1774345754770644035,,\n'
                 '1,2,delay_req,,,1774345755795996334,1774345755796004528\n'
                 '2,3,sync,1774345756770539168,1774345756770547331,,\n')
    d=load_directions(p)
    assert len(d)==2
    assert d.forward.iloc[0]==8163
    assert d.reverse.iloc[0]==8194
    assert d.raw.iloc[0]==-15.5
    # Future sync must not affect the already emitted first value.
    assert d.seq_id.tolist()==[1,2]


def test_holm_known_example():
    assert np.allclose(holm([.01,.04,.03]),[.03,.06,.06])


def test_settings_selected_only_from_explicit_validation_rows():
    rows=[dict(method='joint_imm',kp=.1,drift_sd=.002,rmse=2.),
          dict(method='joint_imm',kp=.6,drift_sd=.002,rmse=1.)]
    assert choose(rows)=={'joint_imm':[.6,.002]}
