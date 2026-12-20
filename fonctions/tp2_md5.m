function h = tp2_md5(f)
%TP2_MD5  Empreinte MD5 d'un fichier (détection des copies renommées).
fid = fopen(f,'r'); b = fread(fid,inf,'*uint8'); fclose(fid);
md  = java.security.MessageDigest.getInstance('MD5');
d   = typecast(md.digest(b),'uint8');
h   = string(lower(reshape(dec2hex(d)',1,[])));
end
